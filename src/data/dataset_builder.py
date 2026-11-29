"""Local source adapters, strict target validation and group-disjoint splits."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from src.data.preprocessing import read_rows, write_rows, parse, fingerprint
from src.data.json_generator import json_record, synthetic_json
from src.data.sql_processor import sql_record, database_schema, synthetic_sql
from src.data.tool_generator import tool_record, synthetic_tools
from src.validators.json_validator import validate_json
from src.validators.tool_validator import validate_tool
from src.validators.sql_validator import validate_sql

def iter_sources(root, limit, report):
    def rows(path):
        for i, row in enumerate(read_rows(path)):
            if limit and i >= limit:
                break
            yield row
    for p in sorted((root / 'structured-extraction').glob('*.parquet')):
        if p.stem == 'showcase':
            continue
        for r in rows(p):
            record = json_record(r['document'], r['schema'], r['extraction'], 'liquid')
            record['group'] = r.get('id', fingerprint(r['document']))
            yield record, 'test' if p.stem.startswith('test') else None
    for p in sorted((root / 'synthetic_text_to_sql').glob('*.parquet')):
        for r in rows(p):
            yield sql_record(r['sql_prompt'], r['sql_context'], r['sql'], 'gretel', dialect='postgres', group=fingerprint(r['sql_context'])), 'test' if 'test' in p.name else None
    dbs = {p.stem: p for p in (root / 'spider-assets').rglob('*.sqlite') if 'database' in p.parts and '__MACOSX' not in p.parts}
    for p in sorted((root / 'spider').rglob('*.parquet')):
        for r in rows(p):
            db = dbs.get(r['db_id'])
            if not db:
                report['spider_missing_database'] += 1
                continue
            yield sql_record(r['question'], database_schema(db), r['query'], 'spider', db, group=r['db_id']), 'test' if 'validation' in p.name else None
    for p in sorted((root / 'hermes-function-calling-v1').glob('*.json')):
        for r in rows(p):
            try:
                conv = r['conversations']
                # Only first user/assistant turn: later turns depend on tool results.
                user_index = next(i for i, m in enumerate(conv) if m['from'] == 'human')
                user, answer = conv[user_index]['value'], conv[user_index + 1]['value']
                if conv[user_index + 1]['from'] != 'gpt':
                    raise ValueError('No assistant target')
                if p.name.startswith('json-mode'):
                    schema = parse(r['schema'])
                    if not any(k in schema for k in ('type', 'properties', '$ref', 'anyOf', 'oneOf', 'allOf')):
                        schema = {'type': 'object', 'properties': schema, 'required': list(schema), 'additionalProperties': False}
                    yield json_record(user, schema, answer, 'hermes-json'), None
                else:
                    tools = parse(r['tools']) if r.get('tools') else json.loads(re.search(r'<tools>\s*(.*?)\s*</tools>', conv[0]['value'], re.S)[1])
                    calls = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', answer, re.S)
                    if len(calls) != 1:
                        raise ValueError('Not a single tool call')
                    call = json.loads(calls[0])
                    yield tool_record(user, tools, {'action': 'tool_call', 'tool': call['name'], 'arguments': parse(call['arguments'])}, 'hermes-tool'), None
            except (ValueError, KeyError, TypeError, IndexError, StopIteration):
                report['hermes_unsupported_row'] += 1

def group_key(row):
    if row.get('group'):
        return row['group']
    if row['source'].startswith('synthetic-'):
        return row['id']
    if row['task'] == 'json':
        return fingerprint(row['schema'])
    if row['task'] == 'tool':
        return fingerprint(row['tools'])
    return row.get('group', row['prompt'].split('Question:')[0])

def build(root, output, limit=0, synthetic=300, seed=42, synthetic_only=False):
    if limit < 0 or synthetic < 0:
        raise ValueError('Dataset limits must be nonnegative')
    report = Counter()
    all_rows = [] if synthetic_only else list(iter_sources(root, limit, report))
    if not all_rows and not synthetic_only:
        raise ValueError(f'No source records found in {root}. Check downloads or explicitly use --synthetic-only for a smoke test.')
    for generator in (synthetic_json, synthetic_sql, synthetic_tools):
        all_rows.extend((r, None) for r in generator(synthetic, seed))
    # Reserve official holdouts first; all identical schema/tool/db groups stay out of train.
    reserved = {(r['source'], group_key(r)) for r, split in all_rows if split == 'test'}
    splits = {'train': [], 'validation': [], 'test': []}
    seen = set()
    for r, official in sorted(all_rows, key=lambda item: item[1] != 'test'):
        if r['id'] in seen:
            report['duplicates'] += 1
            continue
        if r['task'] == 'json':
            check = validate_json(r['target'], r['schema'])
        elif r['task'] == 'tool':
            check = validate_tool(r['target'], r['tools'])
        else:
            check = validate_sql(r['target'], db_path=r.get('db_path'), dialect=r['dialect'])
        if not check['valid']:
            report[f'invalid_{r["source"]}'] += 1
            continue
        seen.add(r['id'])
        group = group_key(r)
        if official == 'test' or (r['source'], group) in reserved:
            split = 'test'
        else:
            bucket = int(fingerprint([seed, r['source'], group])[:8], 16) % 100
            split = 'test' if bucket < 10 else 'validation' if bucket < 20 else 'train'
        splits[split].append(r)
    if not splits['train'] or not splits['validation']:
        raise ValueError('Empty split: increase --limit-per-file or use full dataset')
    for split, records in splits.items():
        write_rows(output / f'{split}.jsonl', records)
        report[f'{split}_total'] = len(records)
        for task, count in Counter(r['task'] for r in records).items():
            report[f'{split}_{task}'] = count
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return splits

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('datasets'))
    p.add_argument('--output', type=Path, default=Path('data/processed'))
    p.add_argument('--limit-per-file', type=int, default=0)
    p.add_argument('--synthetic', type=int, default=300)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--synthetic-only', action='store_true', help='Explicitly build template data only for smoke tests')
    a = p.parse_args()
    build(a.root, a.output, a.limit_per_file, a.synthetic, a.seed, a.synthetic_only)

if __name__ == '__main__':
    main()
