import os
import sys
from typing import List
import numpy as np
import fire
import torch
import transformers
from transformers import EarlyStoppingCallback, AutoConfig
import torch.nn as nn
import math
import warnings
from functools import partial
import json
import random
from datasets import Dataset as HFDataset
from torch.utils.data import ConcatDataset
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import POISeqSFTDataset, POICategoryPredSFTDataset, POICategoryHistorySFTDataset, POISid2CategorySFTDataset, UserPreferenceSFTDataset, Preference2UserSFTDataset, POIUserCategory2SidSFTDataset, POISeq2PreferenceSFTDataset, CPTUserTrajectoryDataset

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def collect_special_tokens_from_csvs(user_sid_csv, poi_sid_csv):
    tokens = set()
    if user_sid_csv and os.path.exists(user_sid_csv):
        df = pd.read_csv(user_sid_csv)
        for sid in df['sid']:
            parts = sid.replace('><', '> <').split()
            for part in parts:
                part = part.strip()
                if part:
                    tokens.add(part)
    if poi_sid_csv and os.path.exists(poi_sid_csv):
        df = pd.read_csv(poi_sid_csv)
        for sid in df['sid']:
            parts = sid.replace('><', '> <').split()
            for part in parts:
                part = part.strip()
                if part:
                    tokens.add(part)
    return sorted(list(tokens))

def train(base_model: str='', train_file: str='', eval_file: str='', output_dir: str='', sample: int=-1, seed: int=42, batch_size: int=128, micro_batch_size: int=4, num_epochs: int=10, learning_rate: float=0.0003, cutoff_len: int=512, group_by_length: bool=False, freeze_LLM: bool=False, freeze_embedding: bool=False, wandb_project: str='', wandb_run_name: str='', resume_from_checkpoint: str=None, user_sid_csv: str='', poi_sid_csv: str='', poi_categories_csv: str='', user_pref_json: str='', user_pref_train_json: str='', poi_user_counts_csv: str='', task1_loo_k: int=0, task2_loo_k: int=0, task3_loo_k: int=0, task9_loo_k: int=0, train_from_scratch: bool=False, category: str='POI', train_tasks: str='1,2,3,4,5,6,7,8'):
    set_seed(seed)
    assert base_model, 'Please specify a --base_model'
    gradient_accumulation_steps = batch_size // micro_batch_size
    device_map = 'auto'
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    ddp = world_size != 1
    if ddp:
        device_map = {'': int(os.environ.get('LOCAL_RANK') or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size
    if not train_from_scratch:
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    else:
        config = AutoConfig.from_pretrained(base_model)
        model = AutoModelForCausalLM.from_config(config)
        print('Training from scratch!')
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    new_tokens = collect_special_tokens_from_csvs(user_sid_csv, poi_sid_csv)
    if new_tokens:
        print(f'Tokenizer vocab size before: {len(tokenizer)}')
        added = tokenizer.add_tokens(new_tokens)
        print(f'Added {added} new tokens to tokenizer (actual added count: {added})')
        print(f'Tokenizer vocab size after: {len(tokenizer)}')
        model.resize_token_embeddings(len(tokenizer))
    else:
        print('No new tokens to add.')
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = 'left'
    original_vocab_size = model.get_input_embeddings().weight.shape[0] - len(new_tokens) if new_tokens else model.get_input_embeddings().weight.shape[0]
    if freeze_LLM:
        print('Freezing LLM parameters, only training new token embeddings (if any)')
        for param in model.parameters():
            param.requires_grad = False
        if new_tokens:
            embedding_layer = model.get_input_embeddings()
            embedding_layer.weight.requires_grad = True

            def mask_grad(grad):
                grad[:original_vocab_size].zero_()
                return grad
            embedding_layer.weight.register_hook(mask_grad)
            print(f'Unfrozen {len(new_tokens)} new token embeddings')
        else:
            print('Warning: freeze_LLM=True but no new tokens added. All parameters are frozen.')
    if freeze_embedding:
        print('Freezing entire embedding layer')
        embedding_layer = model.get_input_embeddings()
        embedding_layer.weight.requires_grad = False
    trainable_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    total_params = sum((p.numel() for p in model.parameters()))
    print(f'Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)')
    if isinstance(train_tasks, tuple):
        train_tasks_str = ','.join((str(x) for x in train_tasks))
    elif isinstance(train_tasks, str):
        train_tasks_str = train_tasks
    else:
        train_tasks_str = str(train_tasks)
    task_list = [int(x.strip()) for x in train_tasks_str.split(',') if x.strip()]
    print(f'Training tasks: {task_list}')
    datasets = []
    if 1 in task_list:
        ds1 = POISeqSFTDataset(train_file=train_file, user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False, loo_k=task1_loo_k)
        datasets.append(ds1)
        print(f'Task1 dataset size: {len(ds1)}')
    if 2 in task_list:
        ds2 = POICategoryPredSFTDataset(train_file=train_file, user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, poi_categories_csv=poi_categories_csv, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False, loo_k=task2_loo_k)
        datasets.append(ds2)
        print(f'Task2 dataset size: {len(ds2)}')
    if 3 in task_list:
        ds3 = POICategoryHistorySFTDataset(train_file=train_file, user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, poi_categories_csv=poi_categories_csv, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False, loo_k=task3_loo_k)
        datasets.append(ds3)
        print(f'Task3 dataset size: {len(ds3)}')
    if 9 in task_list:
        ds9 = CPTUserTrajectoryDataset(train_file=train_file, user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False, loo_k=task9_loo_k)
        datasets.append(ds9)
        print(f'Task9 dataset size: {len(ds9)}')
    if 8 in task_list:
        ds8 = POISeq2PreferenceSFTDataset(train_file=train_file, user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, user_pref_train_json=user_pref_train_json, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False)
        datasets.append(ds8)
        print(f'Task8 dataset size: {len(ds8)}')
    if 4 in task_list:
        ds4 = POISid2CategorySFTDataset(poi_sid_csv=poi_sid_csv, poi_categories_csv=poi_categories_csv, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False)
        datasets.append(ds4)
        print(f'Task4 dataset size: {len(ds4)}')
    if 5 in task_list:
        ds5 = UserPreferenceSFTDataset(user_pref_json=user_pref_json, user_sid_csv=user_sid_csv, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False)
        datasets.append(ds5)
        print(f'Task5 dataset size: {len(ds5)}')
    if 6 in task_list:
        ds6 = Preference2UserSFTDataset(user_pref_json=user_pref_json, user_sid_csv=user_sid_csv, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False)
        datasets.append(ds6)
        print(f'Task6 dataset size: {len(ds6)}')
    if 7 in task_list:
        ds7 = POIUserCategory2SidSFTDataset(poi_user_counts_csv=poi_user_counts_csv, user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, poi_categories_csv=poi_categories_csv, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False)
        datasets.append(ds7)
        print(f'Task7 dataset size: {len(ds7)}')
    if len(datasets) == 0:
        raise ValueError('No tasks selected! Please specify at least one task in --train_tasks.')
    elif len(datasets) == 1:
        train_data = datasets[0]
    else:
        train_data = ConcatDataset(datasets)
    print(f'Total training samples: {len(train_data)}')
    try:
        val_data = POISeqSFTDataset(train_file=eval_file, user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, test=False, loo_k=0)
        print(f'Validation samples: {len(val_data)}')
    except Exception as e:
        print(f'Warning: Failed to create validation set: {e}')
        val_data = None

    def collate_fn(batch):
        input_ids = [item['input_ids'] for item in batch]
        attention_mask = [item['attention_mask'] for item in batch]
        labels = [item['labels'] for item in batch]
        max_len = max((len(ids) for ids in input_ids))
        padded_input_ids = []
        padded_attention_mask = []
        padded_labels = []
        for ids, mask, lbl in zip(input_ids, attention_mask, labels):
            pad_len = max_len - len(ids)
            padded_input_ids.append([tokenizer.pad_token_id] * pad_len + ids)
            padded_attention_mask.append([0] * pad_len + mask)
            padded_labels.append([-100] * pad_len + lbl)
        return {'input_ids': torch.tensor(padded_input_ids), 'attention_mask': torch.tensor(padded_attention_mask), 'labels': torch.tensor(padded_labels)}
    training_args = transformers.TrainingArguments(run_name=wandb_run_name if wandb_run_name else 'poi_sft_run', per_device_train_batch_size=micro_batch_size, per_device_eval_batch_size=micro_batch_size, gradient_accumulation_steps=gradient_accumulation_steps, warmup_steps=20, num_train_epochs=num_epochs, learning_rate=learning_rate, bf16=True, logging_steps=1, optim='adamw_torch', eval_strategy='steps' if val_data is not None else 'no', eval_steps=0.0125 if val_data is not None else None, save_strategy='steps', save_steps=0.0125, output_dir=output_dir, save_total_limit=30, load_best_model_at_end=True if val_data is not None else False, ddp_find_unused_parameters=False if ddp else None, report_to='wandb' if wandb_project else 'none')
    trainer = transformers.Trainer(model=model, args=training_args, train_dataset=train_data, eval_dataset=val_data, data_collator=collate_fn, callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] if val_data else None)
    model.config.use_cache = False
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f'Model saved to {output_dir}')
if __name__ == '__main__':
    fire.Fire(train)