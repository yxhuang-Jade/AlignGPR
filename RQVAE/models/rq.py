import torch
import torch.nn as nn
import torch.nn.functional as F
from .vq import VQLayer, EMAVQLayer
from typing import List, Tuple

class ResidualVectorQuantizer(nn.Module):

    def __init__(self, n_e_list: List[int], e_dim: int, vq_type: str='vq', beta: float=0.25, kmeans_init: bool=False, kmeans_iters: int=100, sk_epsilons: List[float]=None, sk_iters: int=100, decay: float=0.99, eps: float=1e-05):
        super().__init__()
        self.n_e_list = n_e_list
        self.e_dim = e_dim
        self.num_quantizers = len(n_e_list)
        self.vq_type = vq_type
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilons = sk_epsilons if sk_epsilons is not None else [0.0] * len(n_e_list)
        self.sk_iters = sk_iters
        self.decay = decay
        self.eps = eps
        if vq_type.lower() == 'ema':
            self.vq_layers = nn.ModuleList([EMAVQLayer(n_e, e_dim, beta, kmeans_init, kmeans_iters, sk_epsilon, sk_iters, decay, eps) for n_e, sk_epsilon in zip(n_e_list, self.sk_epsilons)])
        else:
            self.vq_layers = nn.ModuleList([VQLayer(n_e, e_dim, beta, kmeans_init, kmeans_iters, sk_epsilon, sk_iters) for n_e, sk_epsilon in zip(n_e_list, self.sk_epsilons)])

    def get_codebook(self) -> torch.Tensor:
        all_codebook = []
        for quantizer in self.vq_layers:
            codebook = quantizer.get_codebook()
            all_codebook.append(codebook)
        return torch.stack(all_codebook)

    def forward(self, x: torch.Tensor, use_sk: bool=True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        all_losses = []
        all_indices = []
        x_q = 0
        residual = x
        for quantizer in self.vq_layers:
            x_res, loss, indices = quantizer(residual, use_sk=use_sk)
            residual = residual - x_res
            x_q = x_q + x_res
            all_losses.append(loss)
            all_indices.append(indices)
        mean_losses = torch.stack(all_losses).mean()
        all_indices = torch.stack(all_indices, dim=-1)
        return (x_q, mean_losses, all_indices)

    def generate_codebook(self, x: torch.Tensor, device: torch.device=None) -> torch.Tensor:
        if device is None:
            device = x.device
        self.to(device)
        x = x.to(device)
        residual = x
        for quantization_layer in self.vq_layers:
            if hasattr(quantization_layer, 'init_emb'):
                latent = residual.view(-1, quantization_layer.e_dim)
                quantization_layer.init_emb(latent)
            with torch.no_grad():
                codebook = quantization_layer.get_codebook().to(device)
                d = torch.sum(latent ** 2, dim=1, keepdim=True) + torch.sum(codebook ** 2, dim=1, keepdim=True).t() - 2 * torch.matmul(latent, codebook.t())
                indices = torch.argmin(d, dim=-1)
                x_res = F.embedding(indices, codebook).view(residual.shape)
            residual = residual - x_res
        return residual