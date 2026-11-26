"""Prepare schema compliance, BIRD dev, and BFCL single-call subset, never training data."""
import argparse
import copy
import json
from pathlib import Path
from src.data.preprocessing import read_rows, write_rows, make_record, dumps
from src.data.sql_processor import database_schema, sql_record
from src.data.tool_generator import tool_record

def bfcl_types(value):
    if isinstance(value, list):
        return [bfcl_types(v) for v in value]
    if not isinstance(value, dict):
        return value
    result = {k: bfcl_types(v) for k, v in value.items()}
    if isinstance(result.get('type'), str):
        result['type'] = {'dict': 'object', 'float': 'number', 'int': 'integer', 'str': 'string', 'bool': 'boolean', 'list': 'array', 'tuple': 'array'}.get(result['type'], result['type'])
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('datasets/benchmark'))
    p.add_argument('--output', type=Path, default=Path('data/benchmark'))
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    report = {}
    schemas = []
    # Choose one canonical split only; do not mix duplicate converted configurations.
    for path in (a.root / 'JSONSchemaBench/data').glob('test-*.parquet'):
        for row in read_rows(path):
            schema = json.loads(row['json_schema'])
            schemas.append(make_record('json', 'Generate a JSON value satisfying this schema:\n' + dumps(schema), None, 'JSONSchemaBench-test', schema=schema))
    write_rows(a.output / 'jsonschema.jsonl', schemas[:a.limit or None])
    report['jsonschema'] = len(schemas[:a.limit or None])
    bird = []
    dbs = {p.stem: p for p in (a.root / 'bird').rglob('*.sqlite')}
    for path in (a.root / 'bird').rglob('dev.json'):
        for row in read_rows(path):
            db = dbs.get(row['db_id'])
            if db:
                bird.append(sql_record(row['question'] + '\nEvidence: ' + row.get('evidence', ''), database_schema(db), row['SQL'], 'BIRD-dev', db, group=row['db_id']))
    write_rows(a.output / 'bird.jsonl', bird[:a.limit or None])
    report['bird'] = len(bird[:a.limit or None])
    bfcl = []
    base = a.root / 'Berkeley-Function-Calling-Leaderboard'
    for category in ['simple', 'live_simple', 'multiple', 'live_multiple']:
        file = f'BFCL_v3_{category}.json'
        if not (base / file).exists() or not (base / 'possible_answer' / file).exists():
            continue
        answers = {r['id']: r['ground_truth'] for r in read_rows_jsonlines(base / 'possible_answer' / file)}
        for row in read_rows_jsonlines(base / file):
            truth = answers.get(row['id'], [])
            if len(truth) != 1 or not isinstance(truth[0], dict) or len(truth[0]) != 1:
                continue
            name, arguments = next(iter(truth[0].items()))
            target = {'action': 'tool_call', 'tool': name, 'arguments': {k: vals[0] for k, vals in arguments.items() if vals and vals[0] != ''}}
            query = '\n'.join(m['content'] for m in row['question'][0])
            record = tool_record(query, bfcl_types(row['function']), target, f'BFCL-v3-{category}')
            record['bfcl_answers'] = truth
            record['original_id'] = row['id']
            bfcl.append(record)
    write_rows(a.output / 'bfcl_single.jsonl', bfcl[:a.limit or None])
    report['bfcl_single'] = len(bfcl[:a.limit or None])
    (a.output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

def read_rows_jsonlines(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

if __name__ == '__main__':
    main()
