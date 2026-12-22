"""Building blocks of the networks: MLPs, running normalizers, mixed-precision and stop-gradient forward passes."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(input_dim: int, hidden: tuple[int, ...], output_dim: int, activation=nn.ELU, layer_norm: bool = False):
    """Linear layers with ``activation`` (and LayerNorm before it) between them; plain linear output."""
    layers, dim = [], input_dim
    for width in hidden:
        layers.append(nn.Linear(dim, width))
        if layer_norm:
            layers.append(nn.LayerNorm(width))
        layers.append(activation())
        dim = width
    layers.append(nn.Linear(dim, output_dim))
    return nn.Sequential(*layers)


def run_mlp(network: nn.Module, x: torch.Tensor, autocast_dtype: torch.dtype | None) -> torch.Tensor:
    """``network(x)`` with its matrix products in ``autocast_dtype`` (None: fp32); the output is fp32."""
    if autocast_dtype is None:
        return network(x)
    with torch.autocast("cuda", dtype=autocast_dtype):
        return network(x).float()


def tied_copy(network: nn.Module) -> nn.Module:
    """A copy of ``network`` whose parameters share its storage (in-place updates of one are seen by the other) but have
    gradients of their own: a second objective's gradient on the same weights, apart from the first one's."""
    copied = copy.deepcopy(network)
    for copied_parameter, parameter in zip(copied.parameters(), network.parameters(), strict=True):
        copied_parameter.data = parameter.data
    return copied


def run_mlp_frozen(network: nn.Sequential, x: torch.Tensor, autocast_dtype: torch.dtype | None) -> torch.Tensor:
    """``run_mlp`` with a stop-gradient on the weights of ``network``: the gradient flows through it to ``x`` but not
    into its parameters (the velocity return trains the velocity encoder through the shared decoder, paper App. B)."""

    def forward(x: torch.Tensor) -> torch.Tensor:
        for layer in network:
            if isinstance(layer, nn.Linear):
                x = F.linear(x, layer.weight.detach(), layer.bias.detach())
            else:
                x = layer(x)
        return x

    if autocast_dtype is None:
        return forward(x)
    with torch.autocast("cuda", dtype=autocast_dtype):
        return forward(x).float()


class RunningNormalizer(nn.Module):
    """Running mean and variance of the data it is updated with; normalizes to zero mean and unit variance.

    It stops updating after ``max_count`` samples. The update runs entirely on the GPU (no host synchronization), so it
    can be captured in a CUDA graph.
    """

    def __init__(self, dim: int, max_count: float = 2e8, epsilon: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count = max_count
        self.epsilon = epsilon

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        """Add the samples of ``x`` (..., dim) to the statistics (parallel variance formula)."""
        x = x.reshape(-1, x.shape[-1]).float()
        num = x.shape[0]
        batch_mean, batch_var = x.mean(0), x.var(0, unbiased=False)
        total = self.count + num
        delta = batch_mean - self.mean
        mean = self.mean + delta * num / total
        var = (self.var * self.count + batch_var * num + delta**2 * self.count * num / total) / total
        # Frozen once max_count samples were seen (tested on the GPU: no host sync)
        live = self.count < self.max_count
        self.mean.copy_(torch.where(live, mean, self.mean))
        self.var.copy_(torch.where(live, var, self.var))
        self.count.copy_(torch.where(live, total, self.count))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.epsilon**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.epsilon**2)


NEVER_FREEZE = math.inf
"""``max_count`` of a normalizer that never stops updating."""
