import json
import pytest
from src.evaluation.suite import load_progress, summarize
from src.data.preprocessing import messages

def test_recovers_only_truncated_tail(tmp_path):
    path = tmp_path / 'predictions.jsonl'
    path.write_bytes(b'{"id":"one"}\n{"id":')
    assert load_progress(path) == [{'id': 'one'}]
    assert path.read_bytes() == b'{"id":"one"}\n'
    path.write_bytes(b'{"id":"one"}')
    assert load_progress(path) == [{'id': 'one'}]
    assert path.read_bytes().endswith(b'\n')
    path.write_bytes(b'broken\n{"id":"one"}\n')
    with pytest.raises(ValueError):
        load_progress(path)

def test_summary_denominators_and_completion():
    details = [{'metrics': {'execution_accuracy': True}},
               {'metrics': {'execution_accuracy': False}},
               {'metrics': {'execution_accuracy': None, 'execution_error': 'Gold failed'}}]
    result = summarize(details, 4)
    assert result['metrics']['execution_accuracy'] == {'mean': 0.5, 'n': 2}
    assert result['execution_exclusions'] == {'Gold failed': 1}
    assert not result['finished']

def test_schema_benchmark_uses_generation_instruction():
    row = {'task': 'json', 'prompt': '{}', 'schema_only': True}
    assert 'schema satisfiability' in messages(row)[0]['content']
