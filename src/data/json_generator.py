from src.data.preprocessing import dumps, make_record, parse

def json_record(text, schema, target, source):
    schema = parse(schema)
    return make_record('json', f'Text:\n{text}\nJSON Schema:\n{dumps(schema)}', dumps(parse(target)), source, schema=schema)

def synthetic_json(count=100, seed=42):
    import random
    rng = random.Random(seed)
    schema = {'type': 'object', 'properties': {'name': {'type': 'string'}, 'age': {'type': ['integer', 'null']}, 'skills': {'type': 'array', 'items': {'type': 'string'}}}, 'required': ['name', 'age', 'skills'], 'additionalProperties': False}
    for i in range(count):
        name = f'Nguyễn Văn {seed}-{i}'
        age = rng.randrange(18, 60)
        missing = i % 4 == 0
        target = {'name': name, 'age': None if missing else age, 'skills': ['Python', 'SQL']}
        text = f'{name}. ' + ('' if missing else f'{age} tuổi. ') + 'Kỹ năng: Python, SQL.'
        yield json_record(text, schema, target, 'synthetic-json')
