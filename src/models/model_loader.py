import json
from pathlib import Path


def validate_adapter(adapter, model_id):
    """Validate a local PEFT export before downloading the base weights."""
    path = Path(adapter)
    if not (path / 'adapter_config.json').is_file():
        raise ValueError(f'Adapter config missing: {path / "adapter_config.json"}')
    if not any((path / name).is_file() for name in ('adapter_model.safetensors', 'adapter_model.bin')):
        raise ValueError(f'Adapter weights missing: {path}')
    metadata = json.loads((path / 'adapter_config.json').read_text(encoding='utf-8'))
    base = metadata.get('base_model_name_or_path')
    if base != model_id:
        raise ValueError(f'Adapter base model {base!r} does not match configured model {model_id!r}')
    return path


def load_model(config, training=False, adapter=None):
    model_id = config.get('model_name', 'Qwen/Qwen2.5-3B-Instruct')
    if training and adapter:
        raise ValueError('Use trainer --resume for training checkpoints; adapter is for inference.')
    adapter_path = validate_adapter(adapter, model_id) if adapter else None
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    quantized = config.get('load_in_4bit', True)
    if quantized and not torch.cuda.is_available():
        raise RuntimeError('QLoRA 4-bit requires an NVIDIA CUDA GPU in this project. Use a GPU machine or load_in_4bit: false for CPU inference.')
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16 if torch.cuda.is_available() else torch.float32
    kwargs = {'torch_dtype': dtype, 'trust_remote_code': False}
    if quantized:
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        kwargs['device_map'] = {'': torch.cuda.current_device()} if training else 'auto'
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not quantized:
        model.to('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer_source = str(adapter_path) if adapter_path and (adapter_path / 'tokenizer_config.json').is_file() else model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right' if training else 'left'
    if training:
        from peft import get_peft_model, prepare_model_for_kbit_training
        from src.models.lora_config import make_lora_config
        if quantized:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, make_lora_config(config.get('lora', {})))
        model.config.use_cache = False
    elif adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model, tokenizer
