"""Offline two-step LoRA smoke test on randomly initialized tiny Qwen, NOT a trained SLM."""
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from peft import get_peft_model
from datasets import Dataset
from src.models.lora_config import make_lora_config
from src.training.trainer import encode_example
from src.data.json_generator import synthetic_json

def main():
    torch.manual_seed(42)
    backend = Tokenizer(WordLevel({'[UNK]': 0, '[PAD]': 1, '[EOS]': 2, 'system': 3, 'user': 4, 'assistant': 5}, unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]')
    tokenizer.chat_template = "{% for message in messages %}{{message['role'] + '\n' + message['content'] + '\n[EOS]\n'}}{% endfor %}{% if add_generation_prompt %}{{'assistant\n'}}{% endif %}"
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=6, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1024, pad_token_id=1, eos_token_id=2))
    model = get_peft_model(model, make_lora_config({'r': 2, 'alpha': 4}))
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    data = Dataset.from_list([encode_example(r, tokenizer, 1024) for r in synthetic_json(4)])
    args = TrainingArguments(output_dir='results/tiny_smoke', max_steps=2, per_device_train_batch_size=2, learning_rate=0.001, save_strategy='no', report_to='none', use_cpu=True, dataloader_pin_memory=False, logging_steps=1)
    trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100))
    result = trainer.train()
    changed = any(not torch.equal(before[n], p.detach()) for n, p in model.named_parameters() if n in before)
    assert changed and torch.isfinite(torch.tensor(result.training_loss)), 'LoRA did not update'
    model.save_pretrained('results/tiny_smoke/adapter')
    tokenizer.save_pretrained('results/tiny_smoke/tokenizer')
    report = {'purpose': 'random tiny Qwen CPU plumbing test, not Qwen2.5-3B training', 'lora_weights_changed': changed, **result.metrics}
    Path('results/tiny_smoke/report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
