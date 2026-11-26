from src.validators.json_validator import strict_loads, validate_json

def json_metrics(output, row):
    valid = validate_json(output, row['schema'])['valid']
    try:
        value = strict_loads(output)
        parsed = True
    except (ValueError, TypeError):
        value, parsed = None, False
    return {'json_parse': parsed, 'schema_compliance': valid, 'exact_match': (parsed and value == strict_loads(row['target'])) if row.get('target') is not None else None}
