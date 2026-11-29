import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.data.json_generator import json_record
from src.data.sql_processor import sql_record
from src.data.tool_generator import tool_record

app = FastAPI(title='StructGen-SLM', version='0.1.0')
STATIC = Path(__file__).resolve().parent / 'static'
app.mount('/static', StaticFiles(directory=STATIC), name='static')
lock = threading.Lock()

@app.get('/', include_in_schema=False)
def index():
    return FileResponse(STATIC / 'index.html')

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
def get_generator():
    from src.inference.generator import Generator
    config = yaml.safe_load(Path(os.getenv('STRUCTGEN_CONFIG', 'configs/qwen_3b_qlora.yaml')).read_text())
    return Generator(config, os.getenv('STRUCTGEN_ADAPTER') or None)

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': get_generator.cache_info().currsize > 0}

@app.post('/generate')
def generate(req: Request):
    try:
        if req.task == 'json':
            if req.schema_definition is None:
                raise ValueError('schema_definition is required')
            row = json_record(req.text, req.schema_definition, {}, 'api')
        elif req.task == 'tool':
            if req.tools is None:
                raise ValueError('tools is required')
            row = tool_record(req.text, req.tools, {}, 'api')
        else:
            if not req.database_schema:
                raise ValueError('database_schema is required')
            row = sql_record(req.text, req.database_schema, '', 'api')
        with lock:
            return get_generator().generate(row, req.max_new_tokens, req.constrained, req.repair_attempts)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except (RuntimeError, OSError) as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
