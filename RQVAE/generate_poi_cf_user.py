import argparse
import json
import logging
import os
import collections
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from datasets import EmbDataset
from models.rqvae import RQVAE

def parse_args():
    parser = argparse.ArgumentParser(description='Generate tokens from RQVAE for users')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--data_path', type=str, required=True, help='Path to input user embedding data')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save generated user tokens')
    parser.add_argument('--batch_size', type=int, default=2048, help='batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='number of workers')
    parser.add_argument('--device', type=str, default='cuda:0', help='device')
    parser.add_argument('--use_sk', type=bool, default=False, help='use sinkhorn algorithm')
    parser.add_argument('--resolve_conflicts', type=bool, default=True, help='resolve conflicts in tokens')
    parser.add_argument('--pca_path', type=str, default=None, help='Path to PCA object (optional)')
    return parser.parse_args()

@torch.no_grad()
def generate_tokens(model, dataloader, device, use_sk=False):
    model.eval()
    all_indices = []
    for batch in tqdm(dataloader, desc='Generating tokens'):
        batch = batch.to(device)
        indices = model.get_indices(batch, use_sk=use_sk)
        all_indices.append(indices.cpu().numpy())
    all_indices = np.concatenate(all_indices, axis=0)
    return all_indices

def indices_to_token_strings(all_indices, codebook_sizes):
    n_users, n_codebooks = all_indices.shape
    user2tokens = {}
    conflict_counter = collections.defaultdict(int)
    for i in range(n_users):
        str_id = ' '.join(map(str, all_indices[i].tolist()))
        conflict_counter[str_id] += 1
    total_conflicts = sum((count - 1 for count in conflict_counter.values() if count > 1))
    conflict_rate = total_conflicts / n_users if n_users > 0 else 0
    letters = [chr(ord('A') + i) for i in range(n_codebooks)]
    for i in range(n_users):
        indices = all_indices[i]
        token_parts = [f'<{letter}_{int(idx)}>' for letter, idx in zip(letters, indices)]
        token_str = ''.join(token_parts)
        user2tokens[i] = token_str
    max_conflict = max(conflict_counter.values()) if conflict_counter else 0
    print(f'Maximum conflict: {max_conflict}')
    print(f'Conflict rate: {conflict_rate:.6f}')
    return (user2tokens, codebook_sizes, max_conflict, conflict_rate)

def resolve_conflicts_with_sinkhorn(model, dataloader, device, all_indices, conflict_groups):
    model.eval()
    for conflict_users in tqdm(conflict_groups, desc='Resolving conflicts'):
        batch = torch.stack([dataloader.dataset[i] for i in conflict_users]).to(device)
        indices = model.get_indices(batch, use_sk=True)
        indices = indices.cpu().numpy()
        for user_idx, user_indices in zip(conflict_users, indices):
            all_indices[user_idx] = user_indices
    return all_indices

def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    logger.info(f'Loading user embeddings from {args.data_path}')
    data = EmbDataset(args.data_path)
    if not os.path.exists(args.model_path):
        logger.error(f'Model file {args.model_path} does not exist. Please train the model first.')
        return
    logger.info(f'Loading model from {args.model_path}')
    checkpoint = torch.load(args.model_path, map_location='cpu')
    checkpoint_args = checkpoint['args']
    model_params = {'in_dim': checkpoint_args.in_dim, 'num_emb_list': checkpoint_args.num_emb_list, 'e_dim': checkpoint_args.e_dim, 'layers': checkpoint_args.layers, 'dropout_prob': checkpoint_args.dropout_prob, 'bn': checkpoint_args.bn, 'loss_type': checkpoint_args.loss_type, 'quant_loss_weight': checkpoint_args.quant_loss_weight, 'beta': checkpoint_args.beta, 'kmeans_init': checkpoint_args.kmeans_init, 'kmeans_iters': checkpoint_args.kmeans_iters, 'vq_type': checkpoint_args.vq_type, 'sk_epsilons': checkpoint_args.sk_epsilons, 'sk_iters': checkpoint_args.sk_iters, 'decay': checkpoint_args.decay, 'eps': checkpoint_args.eps}
    pca = None
    if hasattr(checkpoint_args, 'pca_dim') and checkpoint_args.pca_dim > 0:
        pca_path = args.pca_path
        if pca_path is None:
            model_dir = os.path.dirname(args.model_path)
            pca_path = os.path.join(model_dir, 'pca.pkl')
        if os.path.exists(pca_path):
            logger.info(f'Loading PCA object from {pca_path}')
            import pickle
            with open(pca_path, 'rb') as f:
                pca = pickle.load(f)
            logger.info(f'Applying PCA transformation (reducing to {checkpoint_args.pca_dim} dimensions)')
            all_data = []
            for i in range(len(data)):
                all_data.append(data[i].numpy())
            all_data = np.array(all_data)
            all_data = pca.transform(all_data)
            data.embeddings = all_data
            logger.info(f'Data shape after PCA: {all_data.shape}')
        else:
            logger.warning(f'PCA dimension is {checkpoint_args.pca_dim} but PCA object not found at {pca_path}')
    model = RQVAE(**model_params)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(args.device)
    model.eval()
    dataloader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    logger.info('Generating initial user tokens...')
    all_indices = generate_tokens(model, dataloader, args.device, args.use_sk)
    if args.resolve_conflicts:
        logger.info('Checking for conflicts among users...')
        index_dict = collections.defaultdict(list)
        for i, indices in enumerate(all_indices):
            str_id = ' '.join(map(str, indices))
            index_dict[str_id].append(i)
        conflict_groups = [users for users in index_dict.values() if len(users) > 1]
        if conflict_groups:
            logger.info(f'Found {len(conflict_groups)} conflict groups')
            logger.info('Resolving conflicts with sinkhorn algorithm...')
            all_indices = resolve_conflicts_with_sinkhorn(model, dataloader, args.device, all_indices, conflict_groups)
    logger.info('Converting indices to token strings for users...')
    user2tokens, codebook_sizes, max_conflict, conflict_rate = indices_to_token_strings(all_indices, model_params['num_emb_list'])
    logger.info(f'Final maximum conflict: {max_conflict}')
    logger.info(f'Final conflict rate: {conflict_rate:.6f}')
    logger.info(f'Codebook sizes: {codebook_sizes}')
    final_mapping = {}
    for user_idx, token_str in user2tokens.items():
        final_mapping[str(user_idx)] = token_str
    logger.info(f'Saving user tokens to {args.output_path}')
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, 'w') as f:
        json.dump({'user2tokens': final_mapping, 'codebook_sizes': codebook_sizes, 'max_conflict': max_conflict, 'conflict_rate': conflict_rate, 'model_path': args.model_path, 'pca_applied': pca is not None, 'pca_dim': checkpoint_args.pca_dim if hasattr(checkpoint_args, 'pca_dim') else None}, f, indent=2)
    logger.info('User token generation completed!')
    
if __name__ == '__main__':
    main()
