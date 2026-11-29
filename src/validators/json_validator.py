import json
import math
from jsonschema import FormatChecker, validators
from referencing import Registry

def strict_loads(text):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError(f'Duplicate key: {k}')
            result[k] = v
        return result
    def bad_constant(value):
        raise ValueError(f'Non-finite JSON number: {value}')
    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f'Non-finite JSON number: {value}')
        return number
    return json.loads(text, object_pairs_hook=pairs, parse_constant=bad_constant, parse_float=finite_float)

def validate_json(text, schema):
    try:
        value = strict_loads(text)
        cls = validators.validator_for(schema)
        cls.check_schema(schema)
        # Empty registry prevents network retrieval of untrusted external $refs.
        cls(schema, format_checker=FormatChecker(), registry=Registry()).validate(value)
        return {'valid': True, 'errors': []}
    except Exception as e:
        return {'valid': False, 'errors': [str(e)[:1500]]}
