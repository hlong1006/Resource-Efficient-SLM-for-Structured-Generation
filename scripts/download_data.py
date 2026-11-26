"""Resume missing public datasets; never execute downloaded repository code."""
import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
HF = {
    'liquid': ('LiquidAI/structured-extraction', 'structured-extraction'),
    'hermes': ('NousResearch/hermes-function-calling-v1', 'hermes-function-calling-v1'),
    'spider': ('xlangai/spider', 'spider'),
    'gretel': ('gretelai/synthetic_text_to_sql', 'synthetic_text_to_sql'),
    'jsonschema': ('epfl-dlab/JSONSchemaBench', 'benchmark/JSONSchemaBench'),
    'bfcl': ('gorilla-llm/Berkeley-Function-Calling-Leaderboard', 'benchmark/Berkeley-Function-Calling-Leaderboard'),
}

def download(url, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size:
        return
    partial = target.with_suffix(target.suffix + '.part')
    for attempt in range(3):
        try:
            start = partial.stat().st_size if partial.exists() else 0
            with requests.get(url, headers={'Range': f'bytes={start}-'} if start else {}, stream=True, timeout=(30, 90)) as r:
                r.raise_for_status()
                mode = 'ab' if r.status_code == 206 and start else 'wb'
                with partial.open(mode) as f:
                    for block in r.iter_content(1024 * 1024):
                        f.write(block)
            partial.replace(target)
            return
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2)

def extract(archive, dest):
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            target = (dest / entry.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError('Unsafe archive path')
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Symlink in archive')
        z.extractall(dest)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--only', nargs='+', default=['structurebench', 'bird', 'spider-assets'])
    args = p.parse_args()
    status = {}
    for name in args.only:
        print(f'Downloading {name}', flush=True)
        try:
            if name in HF:
                from huggingface_hub import snapshot_download
                repo, folder = HF[name]
                snapshot_download(repo, repo_type='dataset', local_dir=ROOT / 'datasets' / folder, max_workers=4)
            elif name == 'structurebench':
                archive = ROOT / 'datasets/raw/StructureBench.zip'
                download('https://codeload.github.com/Str-Ben/StructureBench/zip/refs/heads/main', archive)
                extract(archive, ROOT / 'datasets/benchmark/StructureBench')
            elif name == 'bird':
                archive = ROOT / 'datasets/raw/bird-dev.zip'
                download('https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip', archive)
                extract(archive, ROOT / 'datasets/benchmark/bird')
                for nested in (ROOT / 'datasets/benchmark/bird').rglob('*.zip'):
                    marker = nested.with_suffix('.extracted')
                    if not marker.exists():
                        extract(nested, nested.parent)
                        marker.touch()
            elif name == 'spider-assets':
                # Official Spider website links to this Google Drive archive.
                import re
                page = requests.get('https://yale-lily.github.io/spider', timeout=30)
                page.raise_for_status()
                links = re.findall(r'href=[\"\']([^\"\']+)[\"\'][^>]*>\s*Spider Dataset', page.text)
                if not links:
                    raise RuntimeError('Official Spider archive link not found')
                import gdown
                archive = ROOT / 'datasets/raw/spider.zip'
                archive.parent.mkdir(parents=True, exist_ok=True)
                if not archive.exists():
                    match = re.search(r'/d/([^/]+)', links[0]) or re.search(r'[?&]id=([^&]+)', links[0])
                    if not match:
                        raise RuntimeError('Cannot parse Google Drive file ID')
                    result = gdown.download(id=match[1], output=str(archive), resume=True)
                    if not result:
                        raise RuntimeError('Google Drive download unavailable')
                extract(archive, ROOT / 'datasets/spider-assets')
            else:
                raise ValueError(f'Unknown dataset: {name}')
            status[name] = {'status': 'complete'}
        except Exception as e:
            status[name] = {'status': 'failed', 'error': str(e)}
        print(name, status[name], flush=True)
        out = ROOT / 'results/download_status.json'
        out.parent.mkdir(exist_ok=True)
        previous = json.loads(out.read_text()) if out.exists() else {}
        previous.update(status)
        out.write_text(json.dumps(previous, indent=2), encoding='utf-8')
    if any(v['status'] != 'complete' for v in status.values()):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
