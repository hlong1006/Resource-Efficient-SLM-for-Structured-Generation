import json
from pathlib import Path
import pyarrow.parquet as pq

def main():
    report = {}
    for folder in Path('datasets').iterdir():
        if not folder.is_dir():
            continue
        files = [p for p in folder.rglob('*') if p.is_file() and '.cache' not in p.parts]
        entry = {'files': len(files), 'bytes': sum(p.stat().st_size for p in files), 'sqlite_files': sum(p.suffix == '.sqlite' for p in files), 'parquet_rows': {}, 'errors': []}
        for p in files:
            if p.suffix == '.parquet':
                try:
                    entry['parquet_rows'][str(p)] = pq.ParquetFile(p).metadata.num_rows
                except Exception as e:
                    entry['errors'].append({'path': str(p), 'error': str(e)})
            elif p.stat().st_size < 1024 and p.suffix in {'.json', '.sqlite', '.zip'}:
                if p.read_bytes().startswith(b'version https://git-lfs.github.com'):
                    entry['errors'].append({'path': str(p), 'error': 'Git LFS pointer'})
        report[folder.name] = entry
    Path('results').mkdir(exist_ok=True)
    Path('results/data_inventory.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: {a: b for a, b in v.items() if a != 'parquet_rows'} for k, v in report.items()}, indent=2))

if __name__ == '__main__':
    main()
