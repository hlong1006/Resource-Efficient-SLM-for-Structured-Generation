from fastapi.testclient import TestClient
from app.api import app

def test_ui_and_assets_without_loading_model():
    with TestClient(app) as client:
        response = client.get('/')
        assert response.status_code == 200
        assert 'text/html' in response.headers['content-type']
        assert '/static/app.js' in response.text
        for path in ['/static/style.css', '/static/app.js', '/static/examples.json']:
            assert client.get(path).status_code == 200
        assert client.get('/health').json()['model_loaded'] is False
        examples = client.get('/static/examples.json').json()
        assert set(examples) == {'json', 'sql', 'tool'}
        assert all('expected' in r and 'request' in r for r in examples.values())

def test_ui_payloads_reach_generator(monkeypatch):
    import app.api as api
    seen = []
    class Stub:
        def generate(self, row, *args):
            seen.append(row)
            return {'output': '{}', 'validation': {'valid': True, 'errors': []}, 'attempts': [], 'latency_seconds': 1, 'tokens_per_second': 10}
    monkeypatch.setattr(api, 'get_generator', lambda: Stub())
    with TestClient(api.app) as client:
        examples = client.get('/static/examples.json').json()
        for task, data in examples.items():
            response = client.post('/generate', json=data['request'])
            assert response.status_code == 200, response.text
            assert seen[-1]['task'] == task

def test_unavailable_model_is_explicit(monkeypatch):
    import app.api as api
    def unavailable():
        raise RuntimeError('CUDA unavailable')
    monkeypatch.setattr(api, 'get_generator', unavailable)
    with TestClient(api.app) as client:
        request = client.get('/static/examples.json').json()['json']['request']
        result = client.post('/generate', json=request)
        assert result.status_code == 503
        assert 'CUDA unavailable' in result.json()['detail']
