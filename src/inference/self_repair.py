def repair_messages(history, output, errors):
    return history + [{'role': 'assistant', 'content': output}, {'role': 'user', 'content': 'The output failed validation:\n' + '\n'.join(errors) + '\nReturn only the corrected output. Do not add facts absent from the original request.'}]
