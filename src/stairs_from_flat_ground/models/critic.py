"""Critic: value of the imagined states (one per task: their rewards differ)."""

from __future__ import annotations

import torch
import torch.nn as nn

from stairs_from_flat_ground.models.layers import NEVER_FREEZE, RunningNormalizer, mlp, run_mlp


class Critic(nn.Module):
    def __init__(self, input_dim: int, autocast_dtype: torch.dtype | None = torch.bfloat16):
        super().__init__()
        self.autocast_dtype = autocast_dtype
        self.network = mlp(input_dim, (256, 128), 1)
        # Never frozen: the distribution of the imagined states keeps moving as the policy improves
        self.input_normalizer = RunningNormalizer(input_dim, max_count=NEVER_FREEZE)

    def forward(self, critic_input: torch.Tensor) -> torch.Tensor:
        """(..., input_dim) -> (...) value."""
        return run_mlp(self.network, self.input_normalizer(critic_input), self.autocast_dtype).squeeze(-1)
