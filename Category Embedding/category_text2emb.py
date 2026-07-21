import argparse
import csv
import os
import random
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from utils import clean_text

def load_poi_categories(args):
    csv_path = os.path.join(args.root, 'POI_category.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'CSV file not found: {csv_path}')
    items = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            poi_id = int(row['poi_id'])
            category = row['category'].strip()
            items.append((poi_id, category))
    items.sort(key=lambda x: x[0])
    return items

def preprocess_text(args):
    print('Process text data from POI_category.csv')
    item_text_list = load_poi_categories(args)
    print(f'Total items: {len(item_text_list)}')
    return item_text_list

def generate_item_embedding(args, item_text_list, tokenizer, model, device, word_drop_ratio=-1):
    all_ids, all_texts = zip(*item_text_list)
    total_items = len(all_texts)
    print(f'Start generating embeddings on device {device}...')
    results = []
    batch_size = 1024
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, total_items, batch_size), desc='Generating embeddings'):
            batch_texts = list(all_texts[i:i + batch_size])
            batch_ids = all_ids[i:i + batch_size]
            if word_drop_ratio > 0:
                processed_batch = []
                for text in batch_texts:
                    sent = text.split(' ')
                    new_sent = [wd for wd in sent if random.random() > word_drop_ratio]
                    processed_batch.append(' '.join(new_sent))
                batch_texts = processed_batch
            encoded = tokenizer(batch_texts, max_length=args.max_sent_len, truncation=True, return_tensors='pt', padding=True).to(device)
            input_ids = encoded.input_ids
            attention_mask = encoded.attention_mask
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-09)
            mean_output = sum_embeddings / sum_mask
            mean_output = mean_output.cpu().numpy()
            for idx, emb in zip(batch_ids, mean_output):
                results.append((idx, emb))
    results.sort(key=lambda x: x[0])
    final_embeddings = np.stack([emb for _, emb in results], axis=0)
    print('Final Embeddings shape:', final_embeddings.shape)
    out_filename = f'{args.dataset}.emb-{args.plm_name}-td.npy'
    out_dir = args.output_dir if args.output_dir else args.root
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_filename)
    np.save(out_path, final_embeddings)
    print(f'Saved to {out_path}')

def load_qwen_model(model_path, device):
    print('Loading Qwen Model:', model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.float16, low_cpu_mem_usage=True).to(device)
    return (tokenizer, model)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='POI', help='output filename prefix')
    parser.add_argument('--root', type=str, required=True, help='directory containing POI_category.csv')
    parser.add_argument('--output_dir', type=str, default=None, help='output directory; defaults to root')
    parser.add_argument('--plm_name', type=str, default='qwen', help='model name used in the output filename')
    parser.add_argument('--plm_checkpoint', type=str, required=True, help='path to the Qwen model')
    parser.add_argument('--max_sent_len', type=int, default=2048, help='maximum sequence length')
    parser.add_argument('--word_drop_ratio', type=float, default=-1, help='word drop ratio; -1 disables word drop')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU ID; -1 selects CPU')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    if args.gpu_id >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu_id}')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')
    item_text_list = preprocess_text(args)
    tokenizer, model = load_qwen_model(args.plm_checkpoint, device)
    generate_item_embedding(args, item_text_list, tokenizer, model, device, word_drop_ratio=args.word_drop_ratio)