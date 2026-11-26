def make_lora_config(config):
    from peft import LoraConfig
    return LoraConfig(task_type='CAUSAL_LM', r=config.get('r', 16), lora_alpha=config.get('alpha', 32), lora_dropout=config.get('dropout', 0.05), bias='none', target_modules=config.get('target_modules', ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
