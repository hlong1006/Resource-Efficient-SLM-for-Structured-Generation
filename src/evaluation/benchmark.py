import argparse
import json
from collections import defaultdict
from pathlib import Path
from src.data.preprocessing import read_rows, write_rows
from src.evaluation.json_metrics import json_metrics
from src.evaluation.sql_metrics import sql_metrics
from src.evaluation.tool_metrics import tool_metrics

def score(row, output):
    return {'json': json_metrics, 'sql': sql_metrics, 'tool': tool_metrics}[row['task']](output, row)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/processed/test.jsonl')
    p.add_argument('--config', default='configs/qwen_3b_qlora.yaml')
    p.add_argument('--adapter')
    p.add_argument('--predictions', help='JSONL with id, output; score without loading model')
    p.add_argument('--output', default='results/baseline')
    p.add_argument('--limit', type=int, default=100, help='Per task; 0 means all')
    p.add_argument('--constrained', action='store_true')
    p.add_argument('--repair-attempts', type=int, default=0)
    a = p.parse_args()
    generator, predictions = None, None
    if a.predictions:
        predictions = {r['id']: r['output'] for r in read_rows(a.predictions)}
    else:
        import yaml
        from src.inference.generator import Generator
        generator = Generator(yaml.safe_load(Path(a.config).read_text()), a.adapter)
    details, values, counts = [], defaultdict(list), defaultdict(int)
    for row in read_rows(a.data):
        if a.limit and counts[row['task']] >= a.limit:
            continue
        counts[row['task']] += 1
        try:
            if predictions is not None:
                result = {'output': predictions.get(row['id'], ''), 'missing_prediction': row['id'] not in predictions}
            else:
                result = generator.generate(row, constrained=a.constrained and row['task'] != 'sql', repair_attempts=a.repair_attempts)
        except Exception as e:
            result = {'output': '', 'generation_error': str(e)}
        metrics = score(row, result['output'])
        for key, value in metrics.items():
            if isinstance(value, (bool, int, float)):
                values[f'{row["task"]}/{key}'].append(float(value))
        details.append({'id': row['id'], 'task': row['task'], **result, 'metrics': metrics})
    summary = {k: {'mean': sum(v) / len(v), 'n': len(v)} for k, v in values.items()}
    summary['sample_counts'] = dict(counts)
    summary['generation_errors'] = sum('generation_error' in d for d in details)
    summary['settings'] = vars(a)
    if generator:
        from src.evaluation.resource_metrics import resource_metrics
        summary['resources'] = resource_metrics()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / 'predictions.jsonl', details)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
