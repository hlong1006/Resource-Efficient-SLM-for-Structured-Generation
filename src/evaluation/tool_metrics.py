from src.validators.json_validator import strict_loads
from src.validators.tool_validator import validate_tool

def tool_metrics(output, row):
    metrics = {'tool_schema_valid': validate_tool(output, row['tools'])['valid'], 'action_accuracy': False, 'tool_selection_accuracy': None, 'argument_exact_match': None, 'exact_match': False}
    expected = strict_loads(row['target'])
    try:
        predicted = strict_loads(output)
        if not isinstance(predicted, dict):
            predicted = {}
    except (ValueError, TypeError):
        predicted = {}
    metrics['action_accuracy'] = predicted.get('action') == expected.get('action')
    if expected.get('action') == 'tool_call':
        metrics['tool_selection_accuracy'] = predicted.get('tool') == expected['tool']
        metrics['argument_exact_match'] = predicted.get('arguments') == expected['arguments']
    metrics['exact_match'] = predicted == expected
    if row.get('bfcl_answers'):
        # Local single-call metric, not the official BFCL AST/multi-turn score.
        name, choices = next(iter(row['bfcl_answers'][0].items()))
        args = predicted.get('arguments', {})
        metrics['bfcl_single_allowed_match'] = (
            isinstance(args, dict) and predicted.get('action') == 'tool_call' and predicted.get('tool') == name
            and not set(args) - set(choices)
            and all(args.get(k, '') in accepted for k, accepted in choices.items()))
    return metrics
