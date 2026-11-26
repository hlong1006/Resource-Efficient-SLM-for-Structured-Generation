from collections import Counter
from src.validators.sql_validator import parse_sql, execute_readonly, validate_sql

def sql_metrics(output, row):
    result = {'syntax_valid': validate_sql(output, dialect=row.get('dialect', 'sqlite'))['valid'], 'execution_accuracy': None, 'execution_error': None}
    if not row.get('db_path'):
        result['execution_error'] = 'No SQLite database supplied'
        return result
    try:
        expected = execute_readonly(row['target'], row['db_path'])
    except Exception as e:
        result['execution_error'] = 'Gold execution failed: ' + str(e)
        return result
    try:
        actual = execute_readonly(output, row['db_path'])
        ordered = parse_sql(row['target']).args.get('order') is not None
        result['execution_accuracy'] = actual == expected if ordered else Counter(actual) == Counter(expected)
    except Exception as e:
        result['execution_accuracy'] = False
        result['execution_error'] = str(e)
    return result
