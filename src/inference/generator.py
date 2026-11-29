import argparse
import json
import time
from pathlib import Path
from src.data.preprocessing import messages
from src.validators.json_validator import validate_json
from src.validators.tool_validator import validate_tool, output_schema, CLARIFY_SCHEMA
from src.validators.sql_validator import validate_sql

def validate_output(row, output):
    if row['task'] == 'json':
        result = validate_json(output, row['schema'])
        result['clarification'] = not result['valid'] and validate_json(output, CLARIFY_SCHEMA)['valid']
        return result
    if row['task'] == 'tool':
        return validate_tool(output, row['tools'])
    return validate_sql(output, row.get('db_path'), row.get('dialect', 'sqlite'))

class Generator:
    def __init__(self, config, adapter=None):
        from src.models.model_loader import load_model
        self.model, self.tokenizer = load_model(config, adapter=adapter)
        self.model.eval()
        self.max_input_tokens = config.get('max_input_tokens', 4096)

    def generate(self, row, max_new_tokens=512, constrained=False, repair_attempts=0):
        import torch
        from src.inference.constrained import prefix_constraint
        from src.inference.self_repair import repair_messages
        if constrained and row['task'] == 'sql':
            raise ValueError('SQL grammar-constrained decoding is not implemented; use validation/repair')
        history = messages(row)
        attempts = []
        start = time.perf_counter()
        for _ in range(repair_attempts + 1):
            text = self.tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(text, return_tensors='pt', add_special_tokens=False).to(self.model.device)
            if inputs.input_ids.shape[1] > self.max_input_tokens:
                raise ValueError('Prompt exceeds max_input_tokens; schema will not be silently truncated')
            kwargs = {}
            if constrained:
                schema = output_schema(row['tools']) if row['task'] == 'tool' else row['schema'] if row.get('schema_only') else {'anyOf': [row['schema'], CLARIFY_SCHEMA]}
                kwargs['prefix_allowed_tokens_fn'] = prefix_constraint(self.tokenizer, schema)
            with torch.inference_mode():
                tokens = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.pad_token_id, **kwargs)
            generated = tokens[0, inputs.input_ids.shape[1]:]
            output = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            validation = validate_output(row, output)
            attempts.append({'output': output, 'validation': validation, 'tokens': len(generated)})
            if validation['valid'] or validation.get('clarification'):
                break
            history = repair_messages(history, output, validation['errors'])
        seconds = time.perf_counter() - start
        return {'output': output, 'validation': validation, 'attempts': attempts, 'latency_seconds': seconds, 'tokens_per_second': sum(a['tokens'] for a in attempts) / max(seconds, 1e-9)}

def main(require_adapter=False):
    import yaml
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/qwen_3b_qlora.yaml')
    p.add_argument('--adapter')
    p.add_argument('--input', required=True, help='JSON file with task/prompt/schema or tools')
    p.add_argument('--constrained', action='store_true')
    p.add_argument('--repair-attempts', type=int, default=0)
    p.add_argument('--max-new-tokens', type=int, default=512)
    a = p.parse_args()
    if require_adapter:
        import os
        a.adapter = a.adapter or os.getenv('STRUCTGEN_ADAPTER', 'structgen_experiment_adapter/adapter').strip()
        if not a.adapter:
            p.error('Demo requires a fine-tuned adapter')
        adapter_path = Path(a.adapter)
        if not adapter_path.is_absolute():
            adapter_path = Path(__file__).resolve().parents[2] / adapter_path
        a.adapter = str(adapter_path)
    row = json.loads(Path(a.input).read_text(encoding='utf-8'))
    generator = Generator(yaml.safe_load(Path(a.config).read_text()), a.adapter)
    result = generator.generate(row, a.max_new_tokens, a.constrained, a.repair_attempts)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
