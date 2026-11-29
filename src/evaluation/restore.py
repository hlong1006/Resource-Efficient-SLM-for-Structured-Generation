"""Restore a saved evaluation tree or a single run without losing newer progress."""
import json
from pathlib import Path


def read_predictions(path):
    lines = path.read_bytes().splitlines()
    rows = []
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index == len(lines) - 1:
                break  # A session can stop during the final write.
            raise ValueError(f'Corrupt progress: {path}, line {index + 1}')
        if not isinstance(row, dict) or 'id' not in row or 'metrics' not in row:
            raise ValueError(f'Invalid prediction record: {path}, line {index + 1}')
        rows.append(row)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Duplicate progress IDs: {path}')
    return rows


def restore_progress(source, destination):
    """Destination must mirror source: tree -> tree or run directory -> run directory."""
    source, destination = Path(source), Path(destination)
    manifests = sorted(source.rglob('manifest.json'))
    if not manifests:
        raise ValueError(f'No manifest.json found under {source}')
    plans = []
    for file in manifests:
        origin = file.parent
        target = destination / origin.relative_to(source)
        manifest = json.loads(file.read_text(encoding='utf-8'))
        incoming = read_predictions(origin / 'predictions.jsonl')
        existing = []
        if target.exists() and any(target.iterdir()):
            if not (target / 'manifest.json').is_file():
                raise ValueError(f'Existing progress has no manifest: {target}')
            if json.loads((target / 'manifest.json').read_text(encoding='utf-8')) != manifest:
                raise ValueError(f'Different run settings: {target}. Use a new run tag.')
            if (target / 'predictions.jsonl').exists():
                existing = read_predictions(target / 'predictions.jsonl')
            shared = min(len(existing), len(incoming))
            if existing[:shared] != incoming[:shared]:
                raise ValueError(f'Conflicting predictions: {target}')
        plans.append((origin, target, manifest, incoming, len(existing)))
    outcomes = []
    for origin, target, manifest, incoming, previous in plans:
        adopt = len(incoming) > previous or not (target / 'manifest.json').exists()
        if adopt:
            target.mkdir(parents=True, exist_ok=True)
            payloads = {'manifest.json': json.dumps(manifest, indent=2),
                        'predictions.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in incoming)}
            if (origin / 'summary.json').is_file():
                payloads['summary.json'] = (origin / 'summary.json').read_text(encoding='utf-8')
            for name, content in payloads.items():
                temp = target / (name + '.restore.tmp')
                temp.write_text(content, encoding='utf-8')
                temp.replace(target / name)
        outcomes.append({'path': str(target), 'completed': max(previous, len(incoming)),
                         'action': 'restored' if adopt else 'kept working progress'})
    return outcomes
