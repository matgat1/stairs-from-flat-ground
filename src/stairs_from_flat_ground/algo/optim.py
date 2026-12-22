"""Optimizers (all capturable in CUDA graphs: learning rates are 0-dim device tensors) and the learning-rate schedule.

``MuonAdam``: Muon (Jordan et al. 2024) on the hidden weight matrices of the given MLPs, Adam on their first and last
layers and on every vector. Muon's step is rescaled to the update RMS of Adam (adjust_lr_fn="match_rms_adamw", Liu et
al. 2025), so the Adam learning rate is reused unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


def capturable_adam(parameters, learning_rate: float, betas: tuple[float, float]) -> torch.optim.Adam:
    """Fused Adam with a device learning rate (set it with ``set_learning_rate``)."""
    parameters = list(parameters)
    device = parameters[0].device
    return torch.optim.Adam(
        parameters, lr=torch.tensor(learning_rate, device=device), betas=betas, fused=True, capturable=True
    )


def gated_adam_step(optimizer: torch.optim.Adam, ok: torch.Tensor):
    """Adam step that is skipped where the 0-dim bool ``ok`` is false, without a host read: the fused kernel skips the
    step and undoes the step count when ``found_inf`` is set."""
    optimizer.found_inf = (~ok).float()
    try:
        optimizer.step()
    finally:
        optimizer.found_inf = None


def set_learning_rate(optimizer, learning_rate: float):
    for group in optimizer.param_groups:
        group["lr"].fill_(learning_rate)


class MuonAdam:
    def __init__(self, model: nn.Module, mlps: list[nn.Module], learning_rate: float, betas: tuple[float, float]):
        """Muon on the hidden Linear weights of ``mlps`` (every Linear but each MLP's first and last), Adam on the other
        trainable parameters of ``model``."""
        hidden = {id(layer.weight) for network in mlps for layer in _linear_layers(network)[1:-1]}
        muon_parameters = [p for p in model.parameters() if id(p) in hidden]
        adam_parameters = [p for p in model.parameters() if id(p) not in hidden and p.requires_grad]
        device = muon_parameters[0].device
        self.muon = torch.optim.Muon(
            muon_parameters,
            lr=torch.tensor(learning_rate, device=device),
            weight_decay=0.0,
            adjust_lr_fn="match_rms_adamw",
        )
        self.adam = capturable_adam(adam_parameters, learning_rate, betas)

    @property
    def param_groups(self) -> list[dict]:
        # A property: load_state_dict replaces the group dicts
        return self.muon.param_groups + self.adam.param_groups

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, ok: torch.Tensor):
        """One step, skipped where the 0-dim bool ``ok`` is false (parameters, momenta, Adam moments and step counts
        unchanged). The gradients must be finite (zero them first where they are not)."""
        self._muon_step(ok)
        gated_adam_step(self.adam, ok)

    def _muon_step(self, ok: torch.Tensor):
        """torch.optim.Muon's arithmetic with the device learning rate (torch.optim.Muon reads a tensor learning rate on
        the host, which a captured step would freeze)."""
        for group in self.muon.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.muon.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter.grad, memory_format=torch.preserve_format)
                momentum = state["momentum_buffer"]
                momentum.copy_(torch.where(ok, momentum.lerp(parameter.grad, 1 - group["momentum"]), momentum))
                update = parameter.grad.lerp(momentum, group["momentum"]) if group["nesterov"] else momentum
                update = _zeropower_via_newtonschulz(update, group["ns_coefficients"], group["ns_steps"], group["eps"])
                ratio = _adjust_lr(1.0, group["adjust_lr_fn"], parameter.shape)
                # fp32 product (a bf16 update times a 0-dim tensor would stay bf16)
                change = update.to(parameter.dtype) * (group["lr"] * -ratio)
                parameter.add_(torch.where(ok, change, 0.0))

    def state_dict(self) -> dict:
        return {"muon": self.muon.state_dict(), "adam": self.adam.state_dict()}

    def load_state_dict(self, state: dict):
        learning_rates = [group["lr"] for group in self.param_groups]
        self.muon.load_state_dict(state["muon"])
        self.adam.load_state_dict(state["adam"])
        # Keep the device learning-rate tensors (the training loop fills them)
        for group, learning_rate in zip(self.param_groups, learning_rates, strict=True):
            learning_rate.fill_(float(group["lr"]))
            group["lr"] = learning_rate


def _linear_layers(module: nn.Module) -> list[nn.Linear]:
    return [layer for layer in module.modules() if isinstance(layer, nn.Linear)]


@dataclass
class LearningRateSchedule:
    """Cosine decay of the base learning rate to 3 % over ``decay_iterations``; the policy learning rate starts at
    ``policy_multiplier`` x the base one and ramps to 1 x over ``ramp_iterations`` once triggered (the training return
    reached ``trigger_return``, or the iteration ``trigger_deadline`` came)."""

    base: float
    decay_iterations: int
    policy_multiplier: float = 1.0
    trigger_return: float = 0.0
    """0: the policy multiplier never ramps down."""
    trigger_deadline: int = 0
    """0: no deadline."""
    ramp_iterations: int = 300
    triggered_at: int | None = None

    def base_rate(self, iteration: int) -> float:
        if iteration >= self.decay_iterations:
            return self.base * 0.03
        return self.base * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * iteration / self.decay_iterations)))

    def policy_multiplier_at(self, iteration: int) -> float:
        if self.triggered_at is None:
            return self.policy_multiplier
        progress = min(1.0, (iteration - self.triggered_at) / max(self.ramp_iterations, 1))
        return self.policy_multiplier + (1.0 - self.policy_multiplier) * progress

    def maybe_trigger(self, iteration: int, training_return: float) -> str | None:
        """Called at each log with the mean training return; returns the reason when it triggers now."""
        if self.trigger_return <= 0 or self.triggered_at is not None:
            return None
        if training_return >= self.trigger_return:
            reason = f"training return {training_return:.3f} >= {self.trigger_return}"
        elif self.trigger_deadline > 0 and iteration >= self.trigger_deadline:
            reason = f"deadline {self.trigger_deadline}"
        else:
            return None
        self.triggered_at = iteration
        return reason
