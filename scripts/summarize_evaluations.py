"""Verify and consolidate completed local evaluation runs without double counting resumes."""
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'spider': {
        v: f'structgen_evaluation_results/evaluation_results/plain/spider/{v}'
        for v in ['baseline', 'finetuned']
    },
    'bfcl': {
        v: f'Evaluation_bcfl,json/StructGen-Eval/evaluation_results/plain/bfcl/{v}'
        for v in ['baseline', 'finetuned']
    },
    'jsonschema': {
        'baseline': 'results_json/StructGen-Eval/evaluation_results/plain/jsonschema/baseline',
        'finetuned': 'structgen_evaluation_results_last/evaluation_results/plain/jsonschema/finetuned',
    },
}

def read_run(relative):
    folder = ROOT / relative
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    with (folder / 'predictions.jsonl').open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len({r['id'] for r in rows}) == len(rows), relative
    assert len(rows) == summary['completed'], relative
    return summary, manifest, rows

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', type=Path, help='JSON mapping benchmark -> baseline/finetuned result directories')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/evaluation_summary.json')
    parser.add_argument('--skip-historical', action='store_true', help='Do not audit legacy resume folders')
    args = parser.parse_args()
    sources_map = json.loads(args.sources.read_text(encoding='utf-8')) if args.sources else SOURCES
    missing = [str(ROOT / path) for pair in sources_map.values() for path in pair.values() if not (ROOT / path / 'predictions.jsonl').is_file()]
    if missing:
        parser.error('Raw evaluation outputs are not bundled in Git. Restore them or use --sources with your own paths. Missing: ' + ', '.join(missing))
    result = {'scope': 'Local plain evaluation; not official leaderboard scores', 'benchmarks': {}, 'historical_checks': []}
    adapter_hashes = set()
    for benchmark, sources in sources_map.items():
        runs = {v: read_run(path) for v, path in sources.items()}
        bs, bm, br = runs['baseline']
        fs, fm, fr = runs['finetuned']
        assert bs['finished'] and fs['finished']
        assert bs['total'] == fs['total'] == len(br) == len(fr)
        assert [r['id'] for r in br] == [r['id'] for r in fr]
        ignored = {'adapter_sha256', 'adapter_config_sha256'}
        assert {k: v for k, v in bm.items() if k not in ignored} == {k: v for k, v in fm.items() if k not in ignored}
        assert bm['adapter_sha256'] is None and fm['adapter_sha256']
        adapter_hashes.add(fm['adapter_sha256'])
        table, paired = {}, {}
        for metric in bs['metrics']:
            table[metric] = {}
            for variant, (summary, _, rows) in runs.items():
                values = [r['metrics'][metric] for r in rows if isinstance(r['metrics'].get(metric), (bool, int, float))]
                stored = summary['metrics'][metric]
                assert len(values) == stored['n']
                assert math.isclose(sum(values) / len(values), stored['mean'], abs_tol=1e-12)
                table[metric][variant] = {'correct': sum(values), 'n': len(values), 'percent': stored['mean'] * 100}
            table[metric]['delta_percentage_points'] = table[metric]['finetuned']['percent'] - table[metric]['baseline']['percent']
            transitions = Counter((b['metrics'].get(metric), f['metrics'].get(metric)) for b, f in zip(br, fr))
            paired[metric] = {'both_correct': transitions[(True, True)], 'improved': transitions[(False, True)], 'regressed': transitions[(True, False)], 'both_wrong': transitions[(False, False)], 'both_excluded': transitions[(None, None)]}
        result['benchmarks'][benchmark] = {
            'sources': sources, 'total_per_variant': len(br), 'metrics': table, 'paired': paired,
            'generation_errors': {v: s['generation_errors'] for v, (s, _, _) in runs.items()},
            'generation_error_reasons': {v: s['generation_error_reasons'] for v, (s, _, _) in runs.items()},
            'execution_exclusions': {v: s['execution_exclusions'] for v, (s, _, _) in runs.items()},
            'same_failed_generation_ids': {r['id'] for r in br if 'generation_error' in r} == {r['id'] for r in fr if 'generation_error' in r},
            'manifest': fm,
        }
        for variant in ['baseline', 'finetuned']:
            complete = runs[variant][2]
            for root in ([] if args.skip_historical else ['Evaluation_bcfl,json', 'results_json']):
                historical = f'{root}/StructGen-Eval/evaluation_results/plain/{benchmark}/{variant}'
                if not (ROOT / historical / 'summary.json').exists() or historical == sources[variant]:
                    continue
                hs, hm, hr = read_run(historical)
                assert hm == runs[variant][1]
                assert [(r['id'], r['output'], r['metrics']) for r in hr] == [(r['id'], r['output'], r['metrics']) for r in complete[:len(hr)]]
                result['historical_checks'].append({'source': historical, 'rows': len(hr), 'status': 'verified duplicate' if len(hr) == len(complete) else 'verified resume prefix'})
    assert len(adapter_hashes) == 1
    result['same_adapter_across_benchmarks'] = True
    result['unique_examples_per_variant'] = sum(b['total_per_variant'] for b in result['benchmarks'].values())
    out = args.output
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, b in result['benchmarks'].items():
        print(name, b['total_per_variant'])
        for k, v in b['metrics'].items():
            print(k, v)
        print('paired:', b['paired'])
    print('Verified historical copies:', len(result['historical_checks']))
    print('Saved:', out)

if __name__ == '__main__':
    main()
