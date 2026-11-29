import hashlib
import json
from pathlib import Path

def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)

def parse(value):
    return json.loads(value) if isinstance(value, str) else value

def read_rows(path):
    path = Path(path)
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()
    elif path.suffix == '.jsonl':
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        yield from json.loads(path.read_text(encoding='utf-8'))

def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(dumps(row) + '\n')

def fingerprint(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()

def make_record(task, prompt, target, source, **metadata):
    return dict(task=task, prompt=prompt, target=target, source=source,
                id=fingerprint([task, prompt]), **metadata)

def messages(row, include_answer=False):
    instruction = {
        'json': 'Return only JSON matching the schema. Extract only supported facts. Omit unknown optional fields; use null only if permitted. If a required fact is missing, return {"action":"clarify","missing_fields":["field"]}.',
        'sql': 'Return only one read-only SQL query using the supplied database schema and dialect. Do not invent tables or columns.',
        'tool': 'Return only JSON. Select one available tool with action=tool_call, tool, arguments. If required information is missing use action=clarify, missing_fields. If no tool fits use action=no_tool. Never execute tools or invent arguments.',
    }[row['task']]
    if row.get('schema_only'):
        instruction = 'Generate only a JSON value satisfying the supplied JSON Schema. This is schema satisfiability, not factual extraction. Do not return a clarification envelope.'
    result = [{'role': 'system', 'content': instruction}, {'role': 'user', 'content': row['prompt']}]
    if include_answer:
        result.append({'role': 'assistant', 'content': row['target']})
    return result
