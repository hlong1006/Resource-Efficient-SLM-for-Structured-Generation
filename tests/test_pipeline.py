import json
import sqlite3
import pytest
from src.validators.json_validator import validate_json
from src.validators.tool_validator import validate_tool
from src.validators.sql_validator import validate_sql, execute_readonly
from src.data.preprocessing import messages
from src.data.json_generator import synthetic_json
from src.data.tool_generator import synthetic_tools
from src.data.sql_processor import sql_record
from src.evaluation.sql_metrics import sql_metrics
from src.evaluation.tool_metrics import tool_metrics
from src.training.trainer import encode_example

@pytest.mark.parametrize('output', ['{"x":true}', '{"x":1,"x":2}', '{"x":NaN}', '```json\n{"x":1}\n```', '{"x":1,"y":2}'])
def test_strict_json(output):
    schema = {'type': 'object', 'properties': {'x': {'type': 'integer'}}, 'required': ['x'], 'additionalProperties': False}
    assert not validate_json(output, schema)['valid']
    assert validate_json('{"x":1}', schema)['valid']

def test_synthetic_targets():
    for row in synthetic_json(10):
        assert validate_json(row['target'], row['schema'])['valid']
    for row in synthetic_tools(10):
        assert validate_tool(row['target'], row['tools'])['valid']

def test_tool_wrong_name_type_and_missing():
    row = next(synthetic_tools())
    for output in [dict(action='tool_call', tool='invented', arguments={}), dict(action='tool_call', tool='search_papers', arguments={'query': 'x', 'year_from': '2025', 'limit': 5}), dict(action='tool_call', tool='search_papers', arguments={'query': 'x'})]:
        assert not validate_tool(json.dumps(output), row['tools'])['valid']

@pytest.fixture
def database(tmp_path):
    db = tmp_path / 'test.sqlite'
    with sqlite3.connect(db) as conn:
        conn.executescript('CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (1),(1),(2);')
    return db

@pytest.mark.parametrize('sql', ['DROP TABLE t', 'DELETE FROM t', 'SELECT 1; SELECT 2', "ATTACH DATABASE 'x' AS other", 'SELECT x INTO other FROM t', "SELECT load_extension('x')"])
def test_readonly(sql, database):
    assert not validate_sql(sql, database)['valid']
    assert execute_readonly('SELECT count(*) FROM t', database) == [(3,)]

def test_sql_execution_duplicates_order_and_missing(database):
    row = sql_record('q', 't(x)', 'SELECT x FROM t', 'test', database)
    assert sql_metrics('SELECT x FROM t ORDER BY x DESC', row)['execution_accuracy']
    assert not sql_metrics('SELECT DISTINCT x FROM t', row)['execution_accuracy']
    row['target'] = 'SELECT x FROM t ORDER BY x'
    assert not sql_metrics('SELECT x FROM t ORDER BY x DESC', row)['execution_accuracy']
    row['db_path'] = None
    assert sql_metrics('SELECT x FROM t', row)['execution_accuracy'] is None

def test_sql_timeout(database):
    with pytest.raises(sqlite3.OperationalError):
        execute_readonly('WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT SUM(x) FROM c', database, timeout=0.01)

class FakeTokenizer:
    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=False, **kwargs):
        text = ''.join(f'<{m["role"]}>{m["content"]}!' for m in msgs)
        if add_generation_prompt:
            text += '<assistant>'
        return list(text.encode())

def test_assistant_loss_only_and_no_partial_target():
    row = next(synthetic_json())
    tokenizer = FakeTokenizer()
    item = encode_example(row, tokenizer, 10000)
    prefix = tokenizer.apply_chat_template(messages(row), add_generation_prompt=True)
    assert item['labels'][:len(prefix)] == [-100] * len(prefix)
    assert item['labels'][len(prefix):] == item['input_ids'][len(prefix):]
    assert encode_example(row, tokenizer, len(prefix) + 1) is None

def test_bfcl_allowed_values():
    row = next(synthetic_tools())
    row['target'] = '{"action":"tool_call","tool":"search_papers","arguments":{"query":"memory","limit":5,"year_from":2025}}'
    row['bfcl_answers'] = [{'search_papers': {'query': ['memory', 'Agent Memory'], 'limit': [5], 'year_from': [2025]}}]
    pred = '{"action":"tool_call","tool":"search_papers","arguments":{"query":"Agent Memory","limit":5,"year_from":2025}}'
    assert tool_metrics(pred, row)['bfcl_single_allowed_match']

def test_api_without_model(monkeypatch):
    from fastapi.testclient import TestClient
    import app.api as api
    class Stub:
        def generate(self, row, *args):
            return {'task': row['task'], 'output': '{}'}
    monkeypatch.setattr(api, 'get_generator', lambda: Stub())
    client = TestClient(api.app)
    assert client.post('/generate', json={'task': 'json', 'text': 'hello'}).status_code == 422
    assert client.post('/generate', json={'task': 'json', 'text': 'hello', 'schema_definition': {'type': 'object'}}).status_code == 200

def test_schema_external_ref_does_not_fetch():
    assert not validate_json('{}', {'$ref': 'https://example.invalid/schema.json'})['valid']

def test_group_split_reproducible_and_disjoint(tmp_path):
    from src.data.dataset_builder import build, group_key
    first = build(tmp_path / 'raw', tmp_path / 'one', synthetic=50)
    second = build(tmp_path / 'raw', tmp_path / 'two', synthetic=50)
    assert first == second
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        assert not {r['id'] for r in first[a]} & {r['id'] for r in first[b]}
        assert not {(r['source'], group_key(r)) for r in first[a]} & {(r['source'], group_key(r)) for r in first[b]}

def test_json_schema_without_ground_truth():
    from src.evaluation.json_metrics import json_metrics
    metrics = json_metrics('{}', {'schema': {'type': 'object'}, 'target': None})
    assert metrics['schema_compliance']
    assert metrics['exact_match'] is None
