import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import kmeans_initialization, sinkhorn_algorithm
from typing import Tuple
import torch.distributed as distributed


class VQBaseLayer(nn.Module):
    def __init__(
        self,
        n_e: int,
        e_dim: int,
        beta: float = 0.25,
        kmeans_init: bool = False,
        kmeans_iters: int = 10,
        sk_epsilon: float = 0.0,
        sk_iters: int = 100,
    ):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        if not kmeans_init:
            self.initted = True
            self.embedding.weight.data.uniform_(
                -1.0 / self.n_e,
                1.0 / self.n_e,
            )
        else:
            self.initted = False
            self.embedding.weight.data.zero_()

    def get_codebook(self) -> torch.Tensor:
        return self.embedding.weight

    def get_codebook_entry(
        self,
        indices: torch.Tensor,
        shape: Tuple = None,
    ) -> torch.Tensor:
        z_q = self.embedding(indices)
        if shape is not None:
            z_q = z_q.view(shape)
        return z_q

    def init_emb(self, data: torch.Tensor) -> None:
        centers = kmeans_initialization(
            data,
            self.n_e,
            self.kmeans_iters,
        )
        self.embedding.weight.data.copy_(centers)
        self.initted = True

    @staticmethod
    def center_distance_for_constraint(
        distances: torch.Tensor,
    ) -> torch.Tensor:
        max_distance = distances.max()
        min_distance = distances.min()

        middle = (max_distance + min_distance) / 2
        amplitude = max_distance - middle + 1e-5
        assert amplitude > 0

        centered_distances = (distances - middle) / amplitude
        return centered_distances

    def forward(
        self,
        x: torch.Tensor,
        use_sk: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class VQLayer(VQBaseLayer):
    def forward(
        self,
        x: torch.Tensor,
        use_sk: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = x.view(-1, self.e_dim)

        if not self.initted and self.training:
            self.init_emb(latent)

        d = (
            torch.sum(latent**2, dim=1, keepdim=True)
            + torch.sum(
                self.embedding.weight**2,
                dim=1,
                keepdim=True,
            ).t()
            - 2 * torch.matmul(latent, self.embedding.weight.t())
        )

        if not use_sk or self.sk_epsilon <= 0:
            indices = torch.argmin(d, dim=-1)
        else:
            d = self.center_distance_for_constraint(d)
            d = d.double()
            q = sinkhorn_algorithm(
                d,
                self.sk_epsilon,
                self.sk_iters,
            )

            if torch.isnan(q).any() or torch.isinf(q).any():
                indices = torch.argmin(d.float(), dim=-1)
            else:
                indices = torch.argmax(q, dim=-1)

        x_q = self.embedding(indices).view(x.shape)

        commitment_loss = F.mse_loss(x_q.detach(), x)
        codebook_loss = F.mse_loss(x_q, x.detach())
        loss = codebook_loss + self.beta * commitment_loss

        x_q = x + (x_q - x).detach()
        indices = indices.view(x.shape[:-1])

        return x_q, loss, indices


class EMAVQLayer(VQBaseLayer):
    def __init__(
        self,
        n_e: int,
        e_dim: int,
        beta: float = 0.25,
        kmeans_init: bool = False,
        kmeans_iters: int = 10,
        sk_epsilon: float = 0.0,
        sk_iters: int = 100,
        decay: float = 0.99,
        eps: float = 1e-5,
    ):
        super().__init__(
            n_e,
            e_dim,
            beta,
            kmeans_init,
            kmeans_iters,
            sk_epsilon,
            sk_iters,
        )

        self.decay = decay
        self.eps = eps

        embed = torch.zeros(self.n_e, self.e_dim)
        self.embedding = nn.Parameter(embed, requires_grad=False)
        nn.init.xavier_normal_(self.embedding)

        self.register_buffer("embed_avg", embed.clone())
        self.register_buffer(
            "cluster_size",
            torch.ones(self.n_e),
        )

        if not kmeans_init:
            self.initted = True
        else:
            self.initted = False

    def get_codebook(self) -> torch.Tensor:
        return self.embedding

    def get_codebook_entry(
        self,
        indices: torch.Tensor,
        shape: Tuple = None,
    ) -> torch.Tensor:
        z_q = F.embedding(indices, self.embedding)
        if shape is not None:
            z_q = z_q.view(shape)
        return z_q

    def init_emb(self, data: torch.Tensor) -> None:
        centers = kmeans_initialization(
            data,
            self.n_e,
            self.kmeans_iters,
        )
        self.embedding.data.copy_(centers)
        self.embed_avg.data.copy_(centers.clone())
        self.cluster_size.data.fill_(1.0)
        self.initted = True

    def forward(
        self,
        x: torch.Tensor,
        use_sk: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = x.view(-1, self.e_dim)

        if not self.initted and self.training:
            self.init_emb(latent)

        d = (
            torch.sum(latent**2, dim=1, keepdim=True)
            + torch.sum(
                self.embedding**2,
                dim=1,
                keepdim=True,
            ).t()
            - 2 * torch.matmul(latent, self.embedding.t())
        )

        indices = torch.argmin(d, dim=-1)
        x_q = F.embedding(indices, self.embedding).view(x.shape)

        if self.training:
            embed_onehot = F.one_hot(
                indices,
                self.n_e,
            ).type(latent.dtype)
            embed_onehot_sum = embed_onehot.sum(0)
            embed_sum = embed_onehot.t() @ latent

            if distributed.is_initialized():
                distributed.all_reduce(
                    embed_onehot_sum,
                    op=distributed.ReduceOp.SUM,
                )
                distributed.all_reduce(
                    embed_sum,
                    op=distributed.ReduceOp.SUM,
                )

            self.cluster_size.data.mul_(self.decay).add_(
                embed_onehot_sum,
                alpha=1 - self.decay,
            )
            self.embed_avg.data.mul_(self.decay).add_(
                embed_sum,
                alpha=1 - self.decay,
            )

            n = self.cluster_size.sum()
            norm_w = (
                n
                * (self.cluster_size + self.eps)
                / (n + self.n_e * self.eps)
            )
            embed_normalized = self.embed_avg / norm_w.unsqueeze(1)
            self.embedding.data.copy_(embed_normalized)

        commitment_loss = F.mse_loss(x_q.detach(), x)
        codebook_loss = F.mse_loss(x_q, x.detach())
        loss = self.beta * commitment_loss

        x_q = x + (x_q - x).detach()
        indices = indices.view(x.shape[:-1])

        return x_q, loss, indices