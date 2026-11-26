"""Build one Kaggle notebook and a portable project/data archive; no upload."""
import ast
import hashlib
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def notebook():
    cells = []
    def md(text):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': textwrap.dedent(text).strip() + '\n'})
    def code(text):
        source = textwrap.dedent(text).strip() + '\n'
        ast.parse(source)
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': source})

    md('''
    # StructGen-SLM: Qwen2.5-3B QLoRA trên Kaggle
    Chỉ cần notebook này và `structgen_kaggle.zip` do dự án tạo.
    Upload ZIP thành Kaggle Dataset riêng, Add Input vào notebook, chọn GPU và bật Internet.
    Chạy các cell theo thứ tự. Mặc định `MODE="smoke"` chỉ train 5 bước để kiểm tra pipeline.
    Sau khi thành công, đổi MODE thành `experiment` để train 1 epoch trên tối đa 3.000 mẫu/task.
    `full` dùng toàn bộ dữ liệu và 2 epoch, chưa cân bằng task. Không có cam kết hoàn tất trong một phiên Kaggle.
    Các cell chạy model bằng subprocess để giải phóng GPU sau mỗi giai đoạn.
    Chưa chạy notebook trên GPU Kaggle; đã kiểm tra cú pháp, dữ liệu và đóng gói cục bộ.
    ''')
    md('## 1. Tìm gói dữ liệu và giải nén vào thư mục có thể ghi')
    code('''
    from pathlib import Path
    import os, sys, json, shutil, subprocess, zipfile

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Pipeline dùng một GPU
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['HF_HOME'] = '/kaggle/working/hf_cache'
    WORK = Path('/kaggle/working/StructGen-SLM')
    # Để None nếu Input chỉ có một bản của gói này; nếu có nhiều, điền đường dẫn ZIP cụ thể.
    INPUT_ZIP = None
    INPUT_DIR = None  # Hoặc thư mục dự án nếu Kaggle đã tự giải nén ZIP
    archive = None
    source_dir = Path(INPUT_DIR) if INPUT_DIR else None
    if INPUT_ZIP:
        archive = Path(INPUT_ZIP)
    elif source_dir is None:
        matches = list(Path('/kaggle/input').rglob('structgen_kaggle.zip'))
        if matches:
            assert len(matches) == 1, f'Có nhiều ZIP: {matches}. Hãy đặt INPUT_ZIP.'
            archive = matches[0]
        else:
            folders = [p.parents[2] for p in Path('/kaggle/input').rglob('trainer.py')
                       if p.parent.name == 'training' and p.parent.parent.name == 'src']
            assert len(folders) == 1, f'Không xác định được gói dự án: {folders}. Hãy đặt INPUT_DIR.'
            source_dir = folders[0]
    WORK.mkdir(parents=True, exist_ok=True)
    if archive:
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                target = (WORK / item.filename).resolve()
                assert target.is_relative_to(WORK.resolve()), 'Unsafe ZIP path'
                assert (item.external_attr >> 16) & 0o170000 != 0o120000, 'Symlink not allowed'
            bundle.extractall(WORK)
    else:
        for folder in ['src', 'app', 'configs', 'examples', 'scripts', 'tests', 'data', 'datasets']:
            if (source_dir / folder).is_dir():
                shutil.copytree(source_dir / folder, WORK / folder, dirs_exist_ok=True)
        shutil.copy2(source_dir / 'requirements.txt', WORK / 'requirements.txt')
    os.chdir(WORK)
    assert Path('src/training/trainer.py').is_file()
    assert Path('data/processed/train.jsonl').is_file()
    def run(*args):
        subprocess.run([sys.executable, *map(str, args)], cwd=WORK, check=True, env=os.environ.copy())
    print('Project:', WORK)
    print(json.loads(Path('data/processed/report.json').read_text()))
    ''')
    md('''
    ## 2. Cài thư viện
    Giữ PyTorch CUDA có sẵn của Kaggle; cài các dependency còn lại từ requirements của dự án.
    Notebook không import torch/transformers vào kernel. Các subprocess sau sẽ thấy thư viện mới.
    Nếu bạn đã tự import các thư viện đó trước cell này, restart kernel rồi chạy lại từ cell 1.
    ''')
    code('''
    requirements = [line.strip() for line in Path('requirements.txt').read_text().splitlines()
                    if line.strip() and not line.startswith('#') and not line.startswith('torch')]
    run('-m', 'pip', 'install', *requirements)
    run('-c', "import torch, transformers, peft, bitsandbytes; "
        "assert torch.cuda.is_available(), 'Bật GPU trong cài đặt Notebook'; "
        "print('torch:', torch.__version__, 'transformers:', transformers.__version__); "
        "print('GPU:', torch.cuda.get_device_name(0)); "
        "print('VRAM GiB:', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))")
    run('-m', 'pytest', '-q', 'tests')
    ''')
    md('''
    ## 3. Chọn chế độ và tạo dữ liệu cho lần chạy
    - `smoke`: tối đa 30 mẫu/task train, 10 mẫu/task validation, 5 bước train.
    - `experiment`: tối đa 3.000 mẫu/task train và 200 mẫu/task validation, 1 epoch.
    - `full`: toàn bộ train/validation, 2 epoch theo cấu hình gốc; SQL chiếm gần 89% train.

    Sampling có seed cố định, chỉ lấy mẫu trong từng split. Dữ liệu gốc không bị sửa.
    Evaluation dùng test riêng: tối đa 30 mẫu/task (smoke), 100 mẫu/task (experiment), toàn bộ (full).
    Các tỷ lệ trên là trước khi loại mẫu quá dài ở bước tokenization.
    ''')
    code('''
    import random
    from collections import Counter, defaultdict
    import yaml

    MODE = 'smoke'  # đổi thành 'experiment' sau lần kiểm tra đầu
    SEED = 42
    RESUME_FROM = None  # thư mục checkpoint-N đầy đủ, KHÔNG phải thư mục final chỉ có adapter
    assert MODE in {'smoke', 'experiment', 'full'}
    caps = {'smoke': {'train': 30, 'validation': 10, 'test': 30},
            'experiment': {'train': 3000, 'validation': 200, 'test': 100},
            'full': {'train': None, 'validation': None, 'test': None}}[MODE]
    selected_dir = Path('data') / ('kaggle_' + MODE)
    selected_dir.mkdir(parents=True, exist_ok=True)
    selection_report = {}
    for split, cap in caps.items():
        buckets = defaultdict(list)
        with Path(f'data/processed/{split}.jsonl').open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                if row.get('db_path'):
                    row['db_path'] = row['db_path'].replace(chr(92), '/')
                    assert Path(row['db_path']).is_file(), row['db_path']
                buckets[row['task']].append(row)
        assert set(buckets) == {'json', 'sql', 'tool'}
        rng = random.Random(SEED)
        selected = []
        for task in sorted(buckets):
            rows = buckets[task]
            rng.shuffle(rows)
            selected.extend(rows if cap is None else rows[:cap])
        rng.shuffle(selected)
        with (selected_dir / f'{split}.jsonl').open('w', encoding='utf-8') as f:
            for row in selected:
                f.write(json.dumps(row, ensure_ascii=False) + '\\n')
        selection_report[split] = dict(Counter(r['task'] for r in selected))
    (selected_dir / 'selection_report.json').write_text(json.dumps(selection_report, indent=2))
    config = yaml.safe_load(Path('configs/qwen_3b_qlora.yaml').read_text())
    config['data_dir'] = selected_dir.as_posix()
    config['output_dir'] = f'checkpoints/kaggle_{MODE}'
    config['epochs'] = 1 if MODE != 'full' else config['epochs']
    config['eval_steps'] = 5 if MODE == 'smoke' else 100
    config['gradient_accumulation_steps'] = 1 if MODE == 'smoke' else 16
    CONFIG = Path('configs') / f'kaggle_{MODE}.yaml'
    CONFIG.write_text(yaml.safe_dump(config, sort_keys=False))
    print(json.dumps(selection_report, indent=2))
    print(CONFIG.read_text())
    ''')
    md('''
    ## 4. Baseline trước fine-tune (tùy chọn)
    Bật khi muốn so sánh model gốc với adapter. Cell này tải Qwen 3B và có thể mất thời gian.
    Dùng cùng test ở cell 3; không dùng constraint hoặc repair ở cả hai lần để so sánh tương ứng.
    Metric SQL execution chỉ có cho mẫu có SQLite (Spider); Gretel vẫn chỉ có kiểm tra cú pháp.
    ''')
    code('''
    RUN_BASELINE = False
    if RUN_BASELINE:
        run('-m', 'src.evaluation.benchmark', '--config', CONFIG,
            '--data', selected_dir / 'test.jsonl', '--limit', '0',
            '--output', f'results/kaggle_{MODE}_baseline')
    else:
        print('Bỏ qua baseline. Đặt RUN_BASELINE=True nếu cần kết quả so sánh.')
    ''')
    md('''
    ## 5. Huấn luyện Qwen2.5-3B QLoRA
    Lần đầu cần Internet để tải trọng số model. Trainer tự dùng FP16/BF16 theo GPU.
    Với smoke, kiểm tra loss hữu hạn, không OOM và tạo được adapter; không đánh giá chất lượng bằng 5 bước này.
    Nếu hết VRAM, sửa `config['max_length'] = 1024` và ghi lại CONFIG ở cell 3 rồi chạy lại.
    Mẫu quá dài bị bỏ hoàn toàn, nên xem báo cáo tokenization sau train.
    ''')
    code('''
    command = ['-m', 'src.training.trainer', '--config', str(CONFIG)]
    if MODE == 'smoke':
        command += ['--max-steps', '5']
    if RESUME_FROM:
        assert Path(RESUME_FROM).is_dir(), RESUME_FROM
        command += ['--resume', str(RESUME_FROM)]
    run(*command)
    ADAPTER = Path(config['output_dir']) / 'final'
    assert (ADAPTER / 'adapter_config.json').is_file()
    print('Adapter:', ADAPTER.resolve())
    print((Path(config['output_dir']) / 'tokenization_report.json').read_text())
    ''')
    md('## 6. Thử JSON, SQL và Tool Calling bằng adapter vừa tạo')
    code('''
    RUN_DEMO = True
    if RUN_DEMO:
        for task in ['json', 'sql', 'tool']:
            print('TASK:', task, flush=True)
            run('-m', 'app.demo', '--config', CONFIG, '--adapter', ADAPTER,
                '--input', f'examples/{task}.json', '--max-new-tokens', '256')
    ''')
    md('''
    ## 7. Đánh giá sau fine-tune (tùy chọn)
    Đặt RUN_EVALUATION=True sau thí nghiệm có ý nghĩa. Adapter smoke chưa có ý nghĩa về chất lượng.
    So sánh `summary.json` với baseline của CÙNG MODE và CÙNG test.
    ''')
    code('''
    RUN_EVALUATION = False
    if RUN_EVALUATION:
        run('-m', 'src.evaluation.benchmark', '--config', CONFIG, '--adapter', ADAPTER,
            '--data', selected_dir / 'test.jsonl', '--limit', '0',
            '--output', f'results/kaggle_{MODE}_finetuned')
        print(Path(f'results/kaggle_{MODE}_finetuned/summary.json').read_text())
    ''')
    md('''
    ## 8. Lưu adapter và kết quả để tải về
    ZIP dưới đây chứa adapter cuối, config và reports; không chứa optimizer state hoặc model gốc.
    Muốn resume training chính xác, lưu thêm thư mục `checkpoint-N` trong output bằng Save Version.
    Phiên sau gắn output phiên trước làm Input, copy checkpoint cần resume sang working và đặt RESUME_FROM.
    Giữ nguyên MODE/config/dữ liệu khi resume. Không dùng adapter smoke làm kết quả cuối của dự án.
    ''')
    code('''
    export = Path('/kaggle/working') / f'structgen_{MODE}_adapter.zip'
    with zipfile.ZipFile(export, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in ADAPTER.rglob('*'):
            if path.is_file():
                z.write(path, Path('adapter') / path.relative_to(ADAPTER))
        for path in [CONFIG, selected_dir / 'selection_report.json']:
            z.write(path, path.as_posix())
        for path in Path(config['output_dir']).glob('*.json*'):
            z.write(path, Path('training_reports') / path.name)
        for folder in [Path(f'results/kaggle_{MODE}_baseline'), Path(f'results/kaggle_{MODE}_finetuned')]:
            for path in folder.rglob('*'):
                if path.is_file():
                    z.write(path, path.as_posix())
    print('Tải về từ Output:', export, 'MiB:', round(export.stat().st_size / 2**20, 2))
    ''')
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 4}

def main():
    nb = notebook()
    notebook_path = ROOT / 'notebooks/00_kaggle_qwen3b.ipynb'
    notebook_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding='utf-8')
    paths = set()
    for folder in ['src', 'app', 'configs', 'examples', 'scripts', 'tests', 'notebooks', 'data/processed']:
        paths.update(p for p in (ROOT / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    paths.update(ROOT / name for name in ['README.md', 'requirements.txt', 'requirements-data.txt'])
    # Include only SQLite databases actually referenced by prepared data, not raw archives.
    for split in ['train', 'validation', 'test']:
        with (ROOT / 'data/processed' / f'{split}.jsonl').open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                if row.get('db_path'):
                    path = (ROOT / row['db_path'].replace('\\', '/')).resolve()
                    if not path.is_relative_to(ROOT) or not path.is_file():
                        raise ValueError(f'Missing or external database: {path}')
                    paths.add(path)
    output = ROOT / 'dist'
    output.mkdir(exist_ok=True)
    archive = output / 'structgen_kaggle.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(paths):
            z.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    with archive.open('rb') as f:
        checksum = hashlib.file_digest(f, 'sha256').hexdigest()
    report = {'archive': archive.name, 'files': len(paths), 'bytes': archive.stat().st_size, 'sha256': checksum, 'sqlite_files': sum(p.suffix == '.sqlite' for p in paths)}
    (output / 'manifest.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
