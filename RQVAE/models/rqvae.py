import torch
from torch import nn
from torch.nn import functional as F
from .layers import MLPLayers
from .rq import ResidualVectorQuantizer
from typing import List, Tuple


class RQVAE(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        num_emb_list: List[int] = None,
        e_dim: int = 64,
        layers: List[int] = None,
        dropout_prob: float = 0.0,
        bn: bool = False,
        loss_type: str = "mse",
        quant_loss_weight: float = 1.0,
        beta: float = 0.25,
        kmeans_init: bool = False,
        kmeans_iters: int = 100,
        vq_type: str = "vq",
        sk_epsilons: List[float] = None,
        sk_iters: int = 100,
        decay: float = 0.99,
        eps: float = 1e-5,
    ):
        super(RQVAE, self).__init__()

        self.in_dim = in_dim
        self.num_emb_list = (
            num_emb_list if num_emb_list is not None else [256] * 3
        )
        self.e_dim = e_dim
        self.layers = (
            layers
            if layers is not None
            else [2048, 1024, 512, 256, 128]
        )
        self.dropout_prob = dropout_prob
        self.bn = bn
        self.loss_type = loss_type
        self.quant_loss_weight = quant_loss_weight
        self.beta = beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.vq_type = vq_type
        self.sk_epsilons = sk_epsilons
        self.sk_iters = sk_iters
        self.decay = decay
        self.eps = eps

        self.encode_layer_dims = [self.in_dim] + self.layers + [self.e_dim]
        self.encoder = MLPLayers(
            layers=self.encode_layer_dims,
            dropout=self.dropout_prob,
            bn=self.bn,
        )

        self.rq = ResidualVectorQuantizer(
            self.num_emb_list,
            e_dim,
            vq_type=self.vq_type,
            beta=self.beta,
            kmeans_init=self.kmeans_init,
            kmeans_iters=self.kmeans_iters,
            sk_epsilons=self.sk_epsilons,
            sk_iters=self.sk_iters,
            decay=self.decay,
            eps=self.eps,
        )

        self.decode_layer_dims = self.encode_layer_dims[::-1]
        self.decoder = MLPLayers(
            layers=self.decode_layer_dims,
            dropout=self.dropout_prob,
            bn=self.bn,
        )

    def forward(
        self,
        x: torch.Tensor,
        use_sk: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.encoder(x)
        x_q, rq_loss, indices = self.rq(x, use_sk=use_sk)
        out = self.decoder(x_q)
        return out, rq_loss, indices

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        _, _, indices = self.rq(encoded, use_sk=False)
        return indices

    @torch.no_grad()
    def get_indices(
        self,
        xs: torch.Tensor,
        use_sk: bool = False,
    ) -> torch.Tensor:
        x_e = self.encoder(xs)
        _, _, indices = self.rq(x_e, use_sk=use_sk)
        return indices

    def compute_loss(
        self,
        out: torch.Tensor,
        quant_loss: torch.Tensor,
        xs: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.loss_type == "mse":
            loss_recon = F.mse_loss(out, xs, reduction="mean")
        elif self.loss_type == "l1":
            loss_recon = F.l1_loss(out, xs, reduction="mean")
        else:
            raise ValueError("incompatible loss type")

        loss_total = loss_recon + self.quant_loss_weight * quant_loss
        return loss_total, loss_recon

    def generate_codebook(
        self,
        x: torch.Tensor,
        device: torch.device = None,
    ) -> None:
        if device is None:
            device = next(self.parameters()).device

        self.to(device)
        self.eval()

        with torch.no_grad():
            x = x.to(device)
            encoded = self.encoder(x)
            self.rq.generate_codebook(encoded, device)

        self.train()