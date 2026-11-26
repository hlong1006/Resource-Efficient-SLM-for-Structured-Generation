"""Audit split leakage and execute Spider gold SQL; no model-quality claims."""
import json
from pathlib import Path
from src.data.preprocessing import read_rows
from src.data.dataset_builder import group_key
from src.validators.sql_validator import execute_readonly

def main():
    report, identities, groups = {}, {}, {}
    for split in ['train', 'validation', 'test']:
        rows = list(read_rows(f'data/processed/{split}.jsonl'))
        identities[split] = {r['id'] for r in rows}
        groups[split] = {(r['source'], group_key(r)) for r in rows}
        spider = [r for r in rows if r['source'] == 'spider']
        errors = []
        for row in spider:
            try:
                execute_readonly(row['target'], row['db_path'])
            except Exception as e:
                errors.append({'id': row['id'], 'error': str(e)})
        report[split] = {'samples': len(rows), 'spider_gold_checked': len(spider), 'spider_gold_errors': errors}
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        assert not identities[a] & identities[b], f'Duplicate prompts: {a}/{b}'
        assert not groups[a] & groups[b], f'Group leakage: {a}/{b}'
    report['disjoint_ids_and_source_groups'] = True
    Path('results/processed_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: ({**v, 'spider_gold_errors': len(v['spider_gold_errors'])} if isinstance(v, dict) else v) for k, v in report.items()}, indent=2))

if __name__ == '__main__':
    main()
