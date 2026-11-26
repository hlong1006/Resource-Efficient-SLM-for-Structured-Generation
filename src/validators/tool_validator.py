from src.validators.json_validator import strict_loads, validate_json
from src.data.preprocessing import dumps

CLARIFY_SCHEMA = {'type': 'object', 'properties': {'action': {'const': 'clarify'}, 'missing_fields': {'type': 'array', 'items': {'type': 'string', 'minLength': 1}, 'minItems': 1, 'uniqueItems': True}}, 'required': ['action', 'missing_fields'], 'additionalProperties': False}

def normalize_tools(tools):
    result = []
    for tool in tools:
        tool = dict(tool.get('function', tool))
        params = tool.get('parameters', {'type': 'object', 'properties': {}})
        if 'type' not in params and 'properties' not in params:
            params = {'type': 'object', 'properties': {k: {'type': v} if isinstance(v, str) else v for k, v in params.items()}, 'required': list(params), 'additionalProperties': False}
        tool['parameters'] = params
        result.append(tool)
    if len({t['name'] for t in result}) != len(result):
        raise ValueError('Duplicate tool names')
    return result

def output_schema(tools):
    options = [CLARIFY_SCHEMA, {'type': 'object', 'properties': {'action': {'const': 'no_tool'}}, 'required': ['action'], 'additionalProperties': False}]
    for tool in normalize_tools(tools):
        options.append({'type': 'object', 'properties': {'action': {'const': 'tool_call'}, 'tool': {'const': tool['name']}, 'arguments': tool['parameters']}, 'required': ['action', 'tool', 'arguments'], 'additionalProperties': False})
    return {'anyOf': options}

def validate_tool(text, tools):
    return validate_json(text, output_schema(tools))
