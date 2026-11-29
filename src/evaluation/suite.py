"""Streaming, resumable evaluation. Resume only with identical inputs/settings."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from src.data.preprocessing import read_rows
from src.evaluation.benchmark import score

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def load_progress(path):
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    rows, good_bytes = [], 0
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            if i != len(lines) - 1:
                raise ValueError('Corrupt progress file before last line')
            break
        good_bytes += len(line)
    if good_bytes != len(raw):
        with path.open('r+b') as f:
            f.truncate(good_bytes)
    elif raw and not raw.endswith(b'\n'):
        with path.open('ab') as f:
            f.write(b'\n')
    return rows

def summarize(details, total):
    values = defaultdict(list)
    for item in details:
        for k, v in item['metrics'].items():
            if isinstance(v, (bool, int, float)):
                values[k].append(float(v))
    return {'completed': len(details), 'total': total, 'finished': len(details) == total,
            'generation_errors': sum('generation_error' in r for r in details),
            'generation_error_reasons': dict(Counter(r['generation_error'] for r in details if 'generation_error' in r)),
            'execution_exclusions': dict(Counter(r['metrics'].get('execution_error') for r in details if 'execution_accuracy' in r['metrics'] and r['metrics']['execution_accuracy'] is None)),
            'metrics': {k: {'mean': sum(v) / len(v), 'n': len(v)} for k, v in values.items()}}

def main():
    import yaml
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--config', default='configs/evaluation.yaml')
    p.add_argument('--adapter')
    p.add_argument('--output', required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--max-new-tokens', type=int, default=512)
    p.add_argument('--constrained', action='store_true')
    p.add_argument('--repair-attempts', type=int, default=0)
    a = p.parse_args()
    if a.limit < 0 or a.max_new_tokens <= 0 or a.repair_attempts < 0:
        p.error('limit/repair-attempts must be nonnegative; max-new-tokens must be positive')
    rows = list(read_rows(a.data))
    if a.limit:
        rows = rows[:a.limit]
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Data must be nonempty with unique IDs')
    for row in rows:
        if row.get('db_path') and not Path(row['db_path']).is_file():
            raise FileNotFoundError(row['db_path'])
    config = yaml.safe_load(Path(a.config).read_text())
    manifest = {'data_sha256': digest(a.data), 'config': config, 'adapter_sha256': digest(Path(a.adapter) / 'adapter_model.safetensors') if a.adapter else None,
                'adapter_config_sha256': digest(Path(a.adapter) / 'adapter_config.json') if a.adapter else None,
                'limit': a.limit, 'max_new_tokens': a.max_new_tokens, 'constrained': a.constrained, 'repair_attempts': a.repair_attempts}
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Settings/data/adapter changed. Use a new output folder.')
    else:
        if (out / 'predictions.jsonl').exists():
            raise ValueError('Progress exists without its manifest')
        manifest_path.write_text(json.dumps(manifest, indent=2))
    details = load_progress(out / 'predictions.jsonl')
    if [r['id'] for r in details] != [r['id'] for r in rows[:len(details)]]:
        raise ValueError('Progress IDs are not a prefix of this dataset')
    def save_summary():
        tmp = out / 'summary.json.tmp'
        tmp.write_text(json.dumps(summarize(details, len(rows)), indent=2), encoding='utf-8')
        tmp.replace(out / 'summary.json')
    save_summary()
    if len(details) == len(rows):
        print('Already complete:', out, flush=True)
        return
    from src.inference.generator import Generator
    generator = Generator(config, a.adapter)
    with (out / 'predictions.jsonl').open('a', encoding='utf-8') as f:
        for row in rows[len(details):]:
            try:
                result = generator.generate(row, a.max_new_tokens, a.constrained and row['task'] != 'sql', a.repair_attempts)
            except Exception as e:
                result = {'output': '', 'generation_error': str(e)}
            item = {'id': row['id'], 'source': row['source'], 'task': row['task'], **result, 'metrics': score(row, result['output'])}
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            f.flush()
            details.append(item)
            save_summary()
            print(f'{len(details)}/{len(rows)} {row["source"]}: {item["metrics"]}', flush=True)
    print(json.dumps(summarize(details, len(rows)), indent=2))

if __name__ == '__main__':
    main()
