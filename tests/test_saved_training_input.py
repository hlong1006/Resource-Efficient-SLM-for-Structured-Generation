import json
import zipfile
from pathlib import Path
import pytest
from scripts.build_evaluation_bundle import make_notebook

def adapter_cell():
    return next(c['source'] for c in make_notebook()['cells'] if c['cell_type'] == 'code' and 'TRAIN_OUTPUT = None' in c['source'])

def run_cell(root, work):
    source = adapter_cell().replace('TRAIN_OUTPUT = None', f'TRAIN_OUTPUT = {str(root)!r}', 1)
    ns = {'Path': Path, 'json': json, 'zipfile': zipfile, 'WORK': work}
    exec(compile(source, 'adapter_cell', 'exec'), ns)
    return Path(ns['ADAPTER'])

def create_adapter(path):
    path.mkdir(parents=True)
    (path / 'adapter_config.json').write_text(json.dumps({'base_model_name_or_path': 'Qwen/Qwen2.5-3B-Instruct'}))
    (path / 'adapter_model.safetensors').write_bytes(b'test only')

def test_reads_final_without_copy(tmp_path):
    expected = tmp_path / 'input/StructGen-SLM/checkpoints/kaggle_experiment/final'
    create_adapter(expected)
    assert run_cell(tmp_path / 'input', tmp_path / 'work') == expected.resolve()

def test_ambiguous_final_requires_selection(tmp_path):
    for name in ['a', 'b']:
        create_adapter(tmp_path / name / 'checkpoints/kaggle_experiment/final')
    with pytest.raises(AssertionError, match='ADAPTER_DIR'):
        run_cell(tmp_path, tmp_path / 'work')

def test_adapter_zip_fallback(tmp_path):
    root = tmp_path / 'input'
    root.mkdir()
    with zipfile.ZipFile(root / 'structgen_experiment_adapter.zip', 'w') as z:
        z.writestr('adapter/adapter_config.json', json.dumps({'base_model_name_or_path': 'Qwen/Qwen2.5-3B-Instruct'}))
        z.writestr('adapter/adapter_model.safetensors', b'test only')
        z.writestr('training_reports/unneeded.json', '{}')
    path = run_cell(root, tmp_path / 'work')
    assert (path / 'adapter_model.safetensors').is_file()
    assert not (path.parent / 'training_reports').exists()
