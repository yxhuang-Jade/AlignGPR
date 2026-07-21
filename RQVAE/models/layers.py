import numpy as np
from sklearn.cluster import KMeans
from typing import Union, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as distributed


class MLPLayers(nn.Module):
    def __init__(
        self,
        layers: List[int],
        dropout: float = 0.0,
        activation: str = "relu",
        bn: bool = False,
    ):
        super(MLPLayers, self).__init__()
        self.layers = layers
        self.dropout = dropout
        self.activation = activation
        self.use_bn = bn

        mlp_modules = []
        for idx, (input_size, output_size) in enumerate(
            zip(self.layers[:-1], self.layers[1:])
        ):
            mlp_modules.append(nn.Dropout(p=self.dropout))
            mlp_modules.append(nn.Linear(input_size, output_size))

            if self.use_bn and idx != len(self.layers) - 2:
                mlp_modules.append(nn.BatchNorm1d(num_features=output_size))

            activation_func = activation_layer(
                self.activation,
                output_size,
            )
            if activation_func is not None and idx != len(self.layers) - 2:
                mlp_modules.append(activation_func)

        self.mlp_layers = nn.Sequential(*mlp_modules)
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight.data)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def forward(self, input_feature: torch.Tensor) -> torch.Tensor:
        return self.mlp_layers(input_feature)


def activation_layer(
    activation_name: str = "relu",
    emb_dim: int = None,
) -> nn.Module:
    if activation_name is None:
        activation = None
    elif isinstance(activation_name, str):
        if activation_name.lower() == "sigmoid":
            activation = nn.Sigmoid()
        elif activation_name.lower() == "tanh":
            activation = nn.Tanh()
        elif activation_name.lower() == "relu":
            activation = nn.ReLU()
        elif activation_name.lower() == "leakyrelu":
            activation = nn.LeakyReLU()
        elif activation_name.lower() == "none":
            activation = None
    elif issubclass(activation_name, nn.Module):
        activation = activation_name()
    else:
        raise NotImplementedError(
            f"activation function {activation_name} is not implemented"
        )

    return activation


@torch.no_grad()
def kmeans_initialization(
    samples: torch.Tensor,
    num_clusters: int,
    num_iters: int = 10,
) -> torch.Tensor:
    batch_size = samples.shape[0]
    dim = samples.shape[-1]
    dtype = samples.dtype
    device = samples.device
    x = samples.detach().cpu().numpy()

    cluster = KMeans(
        n_clusters=num_clusters,
        n_init="auto",
        max_iter=num_iters,
    ).fit(x)

    centers = torch.tensor(
        cluster.cluster_centers_,
        dtype=dtype,
        device=device,
    )
    return centers


@torch.no_grad()
def sinkhorn_algorithm(
    distances: torch.Tensor,
    epsilon: float,
    sinkhorn_iterations: int,
) -> torch.Tensor:
    q = torch.exp(-distances / epsilon)

    batch_size = q.shape[0]
    num_clusters = q.shape[1]

    sum_q = q.sum(-1, keepdim=True).sum(-2, keepdim=True)
    q /= sum_q

    for _ in range(sinkhorn_iterations):
        q /= torch.sum(q, dim=1, keepdim=True)
        q /= batch_size

        q /= torch.sum(q, dim=0, keepdim=True)
        q /= num_clusters

    q *= batch_size
    return q