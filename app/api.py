import os
import threading
from functools import lru_cache
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import yaml
from jsonschema import validators
from jsonschema.exceptions import SchemaError
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from src.data.json_generator import json_record
from src.data.sql_processor import sql_record
from src.data.tool_generator import tool_record
from src.validators.tool_validator import normalize_tools
from src.models.model_loader import validate_adapter

@asynccontextmanager
async def lifespan(app):
    # Fail startup if the fine-tuned model cannot be loaded. Never serve baseline.
    await run_in_threadpool(get_generator)
    yield

app = FastAPI(title='StructGen-SLM', version='0.1.0', lifespan=lifespan)
STATIC = Path(__file__).resolve().parent / 'static'
ROOT = STATIC.parents[1]
app.mount('/static', StaticFiles(directory=STATIC), name='static')
lock = threading.Lock()

@app.get('/', include_in_schema=False)
def index():
    return FileResponse(STATIC / 'index.html')

@app.get('/favicon.ico', include_in_schema=False)
def favicon():
    return FileResponse(STATIC / 'favicon.svg', media_type='image/svg+xml')

class Request(BaseModel):
    task: Literal['json', 'sql', 'tool']
    text: str = Field(min_length=1, max_length=30000)
    schema_definition: dict | None = None
    database_schema: str | None = None
    tools: list[dict] | None = None
    constrained: bool = False
    repair_attempts: int = Field(default=0, ge=0, le=2)
    max_new_tokens: int = Field(default=512, ge=1, le=2048)

@lru_cache(maxsize=1)
def get_settings():
    config_path = Path(os.getenv('STRUCTGEN_CONFIG', 'configs/qwen_3b_qlora.yaml'))
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise RuntimeError('Model configuration must be a YAML mapping')
    adapter = os.getenv('STRUCTGEN_ADAPTER', 'structgen_experiment_adapter/adapter').strip()
    if not adapter:
        raise RuntimeError('STRUCTGEN_ADAPTER must not be empty: demo requires a fine-tuned adapter')
    path = Path(adapter)
    adapter = str(path if path.is_absolute() else ROOT / path)
    return config, adapter

@lru_cache(maxsize=1)
def get_generator():
    from src.inference.generator import Generator
    config, adapter = get_settings()
    try:
        if not adapter:
            raise ValueError('Demo requires a fine-tuned adapter')
        validate_adapter(adapter, config.get('model_name', 'Qwen/Qwen2.5-3B-Instruct'))
    except ValueError as e:
        raise RuntimeError(str(e)) from e
    generator = Generator(config, adapter)
    if not getattr(generator.model, 'peft_config', None) or not getattr(generator.model, 'active_adapters', None):
        raise RuntimeError('Adapter was not attached/activated; refusing to serve a base model')
    return generator

@app.get('/health')
def health():
    try:
        config, adapter = get_settings()
        loaded = get_generator.cache_info().currsize > 0
        return {'status': 'ready' if loaded else 'not_ready', 'model_loaded': loaded,
                'adapter_loaded': loaded, 'ready': loaded,
                'model_name': config.get('model_name', 'Qwen/Qwen2.5-3B-Instruct'),
                'mode': 'finetuned', 'adapter_required': True, 'adapter_configured': bool(adapter),
                'load_in_4bit': config.get('load_in_4bit', True)}
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

@app.post('/generate')
def generate(req: Request):
    try:
        if req.task == 'json':
            if req.schema_definition is None:
                raise ValueError('schema_definition is required')
            validators.validator_for(req.schema_definition).check_schema(req.schema_definition)
            row = json_record(req.text, req.schema_definition, {}, 'api')
        elif req.task == 'tool':
            if req.tools is None:
                raise ValueError('tools is required')
            for tool in normalize_tools(req.tools):
                if not isinstance(tool.get('name'), str) or not tool['name'].strip():
                    raise ValueError('Every tool needs a nonempty string name')
                validators.validator_for(tool['parameters']).check_schema(tool['parameters'])
            row = tool_record(req.text, req.tools, {}, 'api')
        else:
            if req.constrained:
                raise ValueError('Constrained decoding supports JSON/tool tasks only')
            if not req.database_schema:
                raise ValueError('database_schema is required')
            row = sql_record(req.text, req.database_schema, '', 'api')
        with lock:
            return get_generator().generate(row, req.max_new_tokens, req.constrained, req.repair_attempts)
    except (ValueError, KeyError, TypeError, SchemaError, AttributeError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except (RuntimeError, OSError, yaml.YAMLError) as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
