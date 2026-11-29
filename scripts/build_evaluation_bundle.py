"""Prepare official Spider dev + independent benchmarks and an evaluation-only Kaggle bundle."""
import ast
import json
import textwrap
import zipfile
from pathlib import Path
from src.data.preprocessing import read_rows, write_rows, fingerprint
from src.data.sql_processor import database_schema, sql_record
from src.validators.sql_validator import execute_readonly

ROOT = Path(__file__).resolve().parents[1]

def prepare(train_file=None):
    folder = ROOT / 'data/evaluation'
    folder.mkdir(parents=True, exist_ok=True)
    report = {}
    original = ROOT / 'datasets/spider-assets/spider_data'
    spider = []
    for i, row in enumerate(read_rows(original / 'dev.json')):
        db = original / 'database' / row['db_id'] / (row['db_id'] + '.sqlite')
        record = sql_record(row['question'], database_schema(db), row['query'], 'spider-validation', db.relative_to(ROOT).as_posix(), group=row['db_id'])
        record['original_index'] = i
        record['id'] = fingerprint(['spider-validation', i, row['db_id'], row['question']])
        spider.append(record)
    train_file = Path(train_file) if train_file else ROOT / 'data/processed/train.jsonl'
    train_dbs = {r['group'] for r in read_rows(train_file) if r['source'] == 'spider'}
    overlap = train_dbs & {r['group'] for r in spider}
    if overlap:
        raise ValueError(f'Spider database overlap with trained split: {overlap}')
    write_rows(folder / 'spider.jsonl', spider)
    report['spider'] = {'samples': len(spider), 'train_database_overlap': sorted(overlap), 'gold_execution_errors': []}
    # Audit gold without discarding any official validation examples.
    for row in spider:
        try:
            execute_readonly(row['target'], ROOT / row['db_path'])
        except Exception as e:
            report['spider']['gold_execution_errors'].append({'id': row['id'], 'error': str(e)})
    for name, filename in [('bird', 'bird'), ('jsonschema', 'jsonschema'), ('bfcl', 'bfcl_single')]:
        rows = list(read_rows(ROOT / 'data/benchmark' / f'{filename}.jsonl'))
        for i, row in enumerate(rows):
            row['id'] = fingerprint([name, i, row['id']])
            if row.get('db_path'):
                row['db_path'] = row['db_path'].replace('\\', '/')
                assert (ROOT / row['db_path']).is_file()
            if name == 'jsonschema':
                row['schema_only'] = True
        write_rows(folder / f'{name}.jsonl', rows)
        report[name] = {'samples': len(rows)}
    (folder / 'preparation_report.json').write_text(json.dumps(report, indent=2))
    return report

def make_notebook():
    cells = []
    def md(s):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': textwrap.dedent(s).strip()})
    def code(s):
        s = textwrap.dedent(s).strip() + '\n'
        ast.parse(s)
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': s, 'execution_count': None, 'outputs': []})
    md('''
    # Đánh giá adapter Qwen3B đã train — không huấn luyện lại
    Add Input output Save Version của notebook train và gói `structgen_evaluation_data.zip` (code + benchmark, không có adapter).
    Hoặc dùng gói `structgen_evaluation.zip` cũ có adapter sẵn. Bật GPU, Internet.
    Output train cung cấp adapter; gói evaluation cung cấp code mới, Spider validation gốc, BIRD, JSONSchemaBench và BFCL.
    Mặc định chạy Spider đầy đủ: model gốc rồi adapter, cùng cấu hình, không constraint/repair.
    Đây là execution accuracy cục bộ, không phải Spider test-suite hoặc BFCL leaderboard chính thức.
    Chưa thực thi generation trên GPU trong lúc tạo notebook.
    ''')
    code('''
    import os, sys, json, shutil, zipfile, subprocess
    from pathlib import Path
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['HF_HOME'] = '/kaggle/working/hf_cache'
    WORK = Path('/kaggle/working/StructGen-Eval')
    WORK.mkdir(parents=True, exist_ok=True)
    INPUT_ZIP = None  # điền nếu Input có nhiều bản gói evaluation
    INPUT_DIR = None  # hoặc thư mục gói đã giải nén có configs/evaluation.yaml
    candidates = (list(Path('/kaggle/input').rglob('structgen_evaluation_data.zip')) or list(Path('/kaggle/input').rglob('structgen_evaluation.zip'))) if not INPUT_ZIP else [Path(INPUT_ZIP)]
    if candidates and not INPUT_DIR:
        assert len(candidates) == 1, candidates
        with zipfile.ZipFile(candidates[0]) as z:
            for item in z.infolist():
                assert (WORK / item.filename).resolve().is_relative_to(WORK.resolve())
                assert (item.external_attr >> 16) & 0o170000 != 0o120000
            z.extractall(WORK)
    else:
        folders = [Path(INPUT_DIR)] if INPUT_DIR else [p.parent.parent for p in Path('/kaggle/input').rglob('evaluation.yaml') if p.parent.name == 'configs']
        assert len(folders) == 1, folders
        for item in folders[0].iterdir():
            if item.is_dir():
                shutil.copytree(item, WORK / item.name, dirs_exist_ok=True)
            else:
                shutil.copy2(item, WORK / item.name)
    os.chdir(WORK)
    def run(*args):
        subprocess.run([sys.executable, *map(str, args)], cwd=WORK, env=os.environ.copy(), check=True)
    requirements = [s.strip() for s in Path('requirements.txt').read_text().splitlines()
                    if s.strip() and not s.startswith('#') and not s.startswith('torch')]
    run('-m', 'pip', 'install', *requirements)
    run('-c', "import torch; assert torch.cuda.is_available(), 'Bật GPU'; print(torch.cuda.get_device_name(0))")
    print(Path('data/evaluation/preparation_report.json').read_text())
    ''')
    md('''
    ## Lấy adapter từ output Save Version của notebook train
    Add Input > Notebook Output, chọn đúng phiên bản đã train xong và lưu file.
    INPUT_DIR/INPUT_ZIP ở cell trên là gói evaluation, KHÔNG phải output train.
    TRAIN_OUTPUT dưới đây là thư mục output train trong /kaggle/input; có thể để None để tự tìm.
    Ưu tiên thư mục checkpoints/kaggle_experiment/final; không dùng checkpoint của smoke.
    Nếu có nhiều adapter final, đặt ADAPTER_DIR rõ ràng. Đọc trực tiếp file từ input, không copy cache model hoặc optimizer.
    Nếu output chỉ chứa structgen_experiment_adapter.zip, cell sẽ chỉ giải nén adapter/ vào working.
    ''')
    code('''
    TRAIN_OUTPUT = None  # ví dụ '/kaggle/input/<notebook-output>' ; xem đường dẫn thật trong Input
    ADAPTER_DIR = None  # hoặc '/kaggle/input/.../StructGen-SLM/checkpoints/kaggle_experiment/final'
    search_root = Path(TRAIN_OUTPUT) if TRAIN_OUTPUT else Path('/kaggle/input')
    assert search_root.is_dir(), search_root
    if ADAPTER_DIR:
        adapter_path = Path(ADAPTER_DIR)
    else:
        finals = sorted({p.parent for p in search_root.rglob('adapter_config.json')
                         if p.parent.name == 'final' and p.parent.parent.name == 'kaggle_experiment'
                         and (p.parent / 'adapter_model.safetensors').is_file()})
        assert len(finals) <= 1, f'Có nhiều adapter: {finals}. Điền ADAPTER_DIR.'
        if finals:
            adapter_path = finals[0]
        else:
            archives = list(search_root.rglob('structgen_experiment_adapter.zip'))
            assert len(archives) <= 1, f'Có nhiều ZIP: {archives}. Điền TRAIN_OUTPUT.'
            if archives:
                extracted = WORK / 'saved_training_output'
                with zipfile.ZipFile(archives[0]) as z:
                    members = [i for i in z.infolist() if i.filename.startswith('adapter/')]
                    for item in members:
                        assert (extracted / item.filename).resolve().is_relative_to(extracted.resolve())
                        assert (item.external_attr >> 16) & 0o170000 != 0o120000
                        z.extract(item, extracted)
                adapter_path = extracted / 'adapter'
            elif TRAIN_OUTPUT is None and (WORK / 'adapter/adapter_config.json').is_file():
                adapter_path = WORK / 'adapter'  # tương thích gói evaluation cũ
            else:
                raise FileNotFoundError('Chưa thấy adapter. Add Input output train có final hoặc ZIP adapter, rồi đặt ADAPTER_DIR/TRAIN_OUTPUT.')
    assert (adapter_path / 'adapter_model.safetensors').is_file(), adapter_path
    adapter_config = json.loads((adapter_path / 'adapter_config.json').read_text())
    assert adapter_config['base_model_name_or_path'] == 'Qwen/Qwen2.5-3B-Instruct'
    ADAPTER = str(adapter_path.resolve())
    print('Adapter được chọn:', ADAPTER)
    print('Base model:', adapter_config['base_model_name_or_path'])
    ''')
    md('''
    ## Khôi phục tiến độ (chỉ cần khi tiếp tục phiên trước)
    Kết quả được flush sau từng câu; để giữ qua phiên Kaggle, Save Version kèm output hoặc tải ZIP tiến độ ở cell cuối.
    Gắn output phiên trước làm Input và điền PREVIOUS_RESULTS là thư mục `evaluation_results` của phiên đó.
    Cùng data/config/adapter/output thì tự bỏ qua các câu đã hoàn thành. Đổi cài đặt phải dùng RUN_TAG khác.
    Giữ nguyên LIMIT khi resume. Tăng LIMIT từ 10 lên 0 cũng phải dùng tag mới.
    ''')
    code('''
    PREVIOUS_RESULTS = None  # ví dụ /kaggle/input/previous-output/StructGen-Eval/evaluation_results
    if PREVIOUS_RESULTS:
        destination = WORK / 'evaluation_results'
        assert not destination.exists() or not any(destination.iterdir()), 'Không ghi đè tiến độ hiện tại'
        shutil.copytree(PREVIOUS_RESULTS, destination, dirs_exist_ok=True)
    ''')
    md('''
    ## Chọn benchmark
    Lần đầu giữ BENCHMARKS=['spider'], LIMIT=0: toàn bộ Spider validation.
    Các phiên tiếp theo đổi sang ['bfcl'], ['jsonschema'], ['bird'], hoặc danh sách nhiều benchmark.
    Model gốc và adapter cùng chạy để so sánh. Có thể thử LIMIT=10 với RUN_TAG='smoke10' trước;
    khi đánh giá đầy đủ dùng LIMIT=0, RUN_TAG='plain'. Không train lại.
    JSONSchemaBench có thể chứa schema ngoài context/không resolve được ref: lỗi được giữ và thống kê, không âm thầm loại.
    ''')
    code('''
    BENCHMARKS = ['spider']
    VARIANTS = ['baseline', 'finetuned']
    LIMIT = 0
    RUN_TAG = 'plain'
    CONFIG = 'configs/evaluation.yaml'
    # ADAPTER đã được chọn ở cell lấy output train; không gán lại ở đây.
    assert set(BENCHMARKS) <= {'spider', 'bird', 'jsonschema', 'bfcl'}
    assert set(VARIANTS) <= {'baseline', 'finetuned'}
    assert Path(ADAPTER, 'adapter_model.safetensors').is_file()
    for benchmark in BENCHMARKS:
        for variant in VARIANTS:
            output = f'evaluation_results/{RUN_TAG}/{benchmark}/{variant}'
            args = ['-m', 'src.evaluation.suite', '--data', f'data/evaluation/{benchmark}.jsonl',
                    '--config', CONFIG, '--output', output, '--limit', str(LIMIT), '--max-new-tokens', '512']
            if variant == 'finetuned':
                args += ['--adapter', ADAPTER]
            print('START:', benchmark, variant, flush=True)
            run(*args)
    ''')
    md('''
    ## Đọc kết quả
    Chỉ dùng báo cáo finished=true làm kết quả đầy đủ. Luôn xem mẫu số n và số generation_errors.
    SQL: syntax_valid và execution_accuracy; gold không chạy được có execution_accuracy=null.
    JSONSchemaBench: schema_compliance, không có extraction exact match.
    BFCL: ưu tiên bfcl_single_allowed_match; đây là subset single-call, không phải điểm BFCL đầy đủ.
    predictions.jsonl lưu output và lỗi từng câu để phân tích.
    ''')
    code('''
    for path in sorted(Path('evaluation_results').rglob('summary.json')):
        summary = json.loads(path.read_text())
        print()
        print('REPORT:', path)
        print(json.dumps(summary, indent=2))
    ''')
    md('''
    ## Xuất kết quả/tiến độ
    Chạy cell này cả khi bạn chủ động dừng cell generation giữa chừng. ZIP không chứa model hoặc database.
    Tải ZIP về gửi vào thư mục results của dự án để so sánh/phân tích lỗi.
    Khi chuyển phiên, cũng có thể Save Version lưu thư mục evaluation_results rồi khôi phục bằng cell trên.
    ''')
    code('''
    export = Path('/kaggle/working/structgen_evaluation_results.zip')
    with zipfile.ZipFile(export, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in Path('evaluation_results').rglob('*'):
            if path.is_file():
                z.write(path, path.as_posix())
        z.write('configs/evaluation.yaml')
        z.write('data/evaluation/preparation_report.json')
    print('Download:', export)
    ''')
    return {'cells': cells, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 4}

def main():
    import os
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--without-adapter', action='store_true', help='Use the saved training notebook output as adapter input')
    parser.add_argument('--train-data', default='data/processed/train.jsonl', help='Training JSONL for the Spider database overlap audit')
    parser.add_argument('--adapter', default='checkpoints/qwen_3b_qlora/final', help='Adapter directory, required unless --without-adapter')
    args = parser.parse_args()
    os.chdir(ROOT)
    report = prepare(args.train_data)
    nb = make_notebook()
    notebook_path = ROOT / 'notebooks/06_kaggle_evaluation.ipynb'
    notebook_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding='utf-8')
    files = {}
    for folder in ['src', 'data/evaluation']:
        for p in (ROOT / folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                files[p.relative_to(ROOT).as_posix()] = p
    for name in ['configs/evaluation.yaml', 'requirements.txt', 'notebooks/06_kaggle_evaluation.ipynb']:
        files[name] = ROOT / name
    if not args.without_adapter:
        adapter = Path(args.adapter)
        for p in adapter.iterdir():
            if p.suffix in {'.json', '.safetensors', '.jinja', '.txt'}:
                files['adapter/' + p.name] = p
        assert 'adapter/adapter_model.safetensors' in files
    for path in (ROOT / 'data/evaluation').glob('*.jsonl'):
        for row in read_rows(path):
            if row.get('db_path'):
                files[row['db_path']] = ROOT / row['db_path']
    output = ROOT / 'dist' / ('structgen_evaluation_data.zip' if args.without_adapter else 'structgen_evaluation.zip')
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
    print(json.dumps({'preparation': report, 'zip_bytes': output.stat().st_size, 'files': len(files)}, indent=2))

if __name__ == '__main__':
    main()
