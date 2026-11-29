import sqlite3
from functools import lru_cache
from pathlib import Path
from src.data.preprocessing import make_record

@lru_cache(maxsize=512)
def database_schema(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        return '\n'.join(row[0] + ';' for row in conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name"))

def sql_record(question, context, target, source, db_path=None, dialect='sqlite', **meta):
    return make_record('sql', f'Dialect: {dialect}\nDatabase schema/context:\n{context}\nQuestion:\n{question}', target, source, db_path=str(db_path) if db_path else None, dialect=dialect, **meta)

def synthetic_sql(count=100, seed=42):
    for i in range(count):
        threshold = seed * 100 + i
        yield sql_record(f'List student names with age greater than {threshold}.', 'CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);', f'SELECT name FROM students WHERE age > {threshold};', 'synthetic-sql')
