"""Objectives over imagined rollouts: the actor's (SHAC) and the critic's targets (GAE), clip-end masks."""

from __future__ import annotations

import torch


def actor_objective(
    reward: torch.Tensor, termination: torch.Tensor, bootstrap_value: torch.Tensor, gamma: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SHAC objective J = sum_{t<H} gamma^t c_t r_t + gamma^H c_H V(s_H), with the survival c_t = prod_{k<t} (1 - d_k).

    reward, termination: (horizon, batch); bootstrap_value: (batch,). Returns J (batch,), c_t (horizon, batch) and
    c_H (batch,). The survival products are a loop of multiplications (cumprod's backward tests for zeros on the host,
    which a CUDA graph cannot capture)."""
    horizon, batch = reward.shape
    survival, alive = torch.ones_like(termination[0]), []
    for step in range(horizon):
        survival = survival * (1 - termination[step])
        alive.append(survival)
    alive_after = torch.stack(alive)  # c_{t+1}
    alive_before = torch.cat((torch.ones(1, batch, device=reward.device), alive_after[:-1]), 0)  # c_t
    discount = gamma ** torch.arange(horizon, device=reward.device, dtype=torch.float32).unsqueeze(-1)
    objective = (discount * alive_before * reward).sum(0) + (gamma**horizon) * alive_after[-1] * bootstrap_value
    return objective, alive_before, alive_after[-1]


def clip_end_masks(
    first_frame: torch.Tensor, clip_end: torch.Tensor, horizon: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masks (horizon, batch) of imagined tracking rollouts started at ``first_frame`` of clips ending at ``clip_end``.

    Transition t goes from frame first_frame + t to first_frame + t + 1 (the frame index stops at the clip end).
    ``clip_ended[t]``: 1 from the transition that reaches the clip's last frame on; that transition is the last
    rewarded one and ends the rollout like a termination (the evaluation also stops at the clip end).
    ``padding[t]``: 1 for the transitions that start at the last frame: they carry no reward."""
    step = torch.arange(horizon, device=first_frame.device).unsqueeze(-1)  # (horizon, 1)
    start = first_frame.unsqueeze(0) + step  # frame each transition starts from, before clamping
    clip_ended = (start + 1 >= clip_end.unsqueeze(0)).float()
    padding = (start >= clip_end.unsqueeze(0)).float()
    return clip_ended, padding


def gae_targets(
    value: torch.Tensor, reward: torch.Tensor, termination: torch.Tensor, gamma: float, lam: float
) -> torch.Tensor:
    """(horizon, batch) GAE(lambda) returns of the imagined transitions; value (horizon + 1, batch), bootstrapped from
    its last row."""
    horizon = reward.shape[0]
    target, targets = value[-1], []
    for step in range(horizon - 1, -1, -1):
        continuation = (1 - lam) * value[step + 1] + lam * target
        target = reward[step] + gamma * (1 - termination[step]) * continuation
        targets.append(target)
    return torch.stack(targets[::-1])
