import sqlite3
import time
from pathlib import Path

def parse_sql(sql, dialect='sqlite'):
    import sqlglot
    from sqlglot import exp
    trees = sqlglot.parse(sql, read=dialect)
    if len(trees) != 1 or not isinstance(trees[0], exp.Query):
        raise ValueError('Exactly one SELECT/query is required')
    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Command, exp.Into)
    if any(isinstance(node, forbidden) for node in trees[0].walk()):
        raise ValueError('Only read-only queries are allowed')
    return trees[0]

def execute_readonly(sql, db_path, timeout=3, max_rows=10000):
    parse_sql(sql)
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    start = time.monotonic()
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    conn.set_authorizer(lambda code, a, b, c, d: sqlite3.SQLITE_OK if code in allowed and not (code == sqlite3.SQLITE_FUNCTION and b in {'load_extension', 'writefile', 'readfile'}) else sqlite3.SQLITE_DENY)
    conn.set_progress_handler(lambda: int(time.monotonic() - start > timeout), 1000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            raise ValueError('Result exceeds row limit; evaluation skipped')
        return rows
    finally:
        conn.close()

def validate_sql(sql, db_path=None, dialect='sqlite'):
    try:
        parse_sql(sql, dialect)
        if db_path:
            execute_readonly(sql, db_path)
        return {'valid': True, 'errors': [], 'execution_checked': bool(db_path)}
    except Exception as e:
        return {'valid': False, 'errors': [str(e)], 'execution_checked': bool(db_path)}
