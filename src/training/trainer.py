import argparse
import json
from pathlib import Path
from src.data.preprocessing import read_rows, messages

def encode_example(row, tokenizer, max_length):
    prefix = tokenizer.apply_chat_template(messages(row), tokenize=True, add_generation_prompt=True, return_dict=False)
    full = tokenizer.apply_chat_template(messages(row, True), tokenize=True, add_generation_prompt=False, return_dict=False)
    if full[:len(prefix)] != prefix:
        raise ValueError('Chat template prefix mismatch; cannot safely mask prompt')
    # Drop long examples, never truncate the structured target into invalid JSON/SQL.
    if len(full) > max_length or len(full) <= len(prefix):
        return None
    return {'input_ids': full, 'attention_mask': [1] * len(full), 'labels': [-100] * len(prefix) + full[len(prefix):]}

def main():
    import yaml
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq, set_seed
    from src.models.model_loader import load_model
    from src.training.callbacks import JsonLogCallback
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/qwen_3b_qlora.yaml')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--resume', default=None)
    a = p.parse_args()
    if a.max_steps is not None and a.max_steps <= 0:
        p.error('--max-steps must be positive')
    config = yaml.safe_load(Path(a.config).read_text())
    for split in ('train', 'validation'):
        path = Path(config['data_dir']) / f'{split}.jsonl'
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing or empty training data: {path}')
    set_seed(config.get('seed', 42))
    model, tokenizer = load_model(config, training=True)
    datasets = {}
    stats = {}
    for split in ['train', 'validation']:
        encoded, skipped = [], 0
        for row in read_rows(config['data_dir'] + '/' + split + '.jsonl'):
            item = encode_example(row, tokenizer, config['max_length'])
            if item is None:
                skipped += 1
            else:
                encoded.append(item)
        if not encoded:
            raise ValueError(f'No usable {split} examples')
        datasets[split] = Dataset.from_list(encoded)
        stats[split] = {'used': len(encoded), 'too_long': skipped}
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'tokenization_report.json').write_text(json.dumps(stats, indent=2))
    (out / 'run_config.yaml').write_text(yaml.safe_dump(config))
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = TrainingArguments(output_dir=str(out), num_train_epochs=config.get('epochs', 2), max_steps=a.max_steps or -1,
        per_device_train_batch_size=config.get('batch_size', 1), per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.get('gradient_accumulation_steps', 16), learning_rate=config.get('learning_rate', 2e-4),
        warmup_ratio=0.03, lr_scheduler_type='cosine', weight_decay=0.01, max_grad_norm=0.3,
        bf16=bf16, fp16=torch.cuda.is_available() and not bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}, optim='adamw_torch',
        logging_steps=10, eval_strategy='steps', eval_steps=config.get('eval_steps', 200),
        save_steps=config.get('eval_steps', 200), save_total_limit=2, report_to='none', seed=config.get('seed', 42),
        dataloader_num_workers=0, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=datasets['train'], eval_dataset=datasets['validation'],
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100), callbacks=[JsonLogCallback()])
    model.print_trainable_parameters()
    trainer.train(resume_from_checkpoint=a.resume)
    trainer.save_model(str(out / 'final'))
    tokenizer.save_pretrained(str(out / 'final'))
    trainer.save_metrics('eval', trainer.evaluate())

if __name__ == '__main__':
    main()
