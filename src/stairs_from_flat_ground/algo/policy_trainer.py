"""Policy and critic updates by backpropagation through imagined rollouts of the world model (SuperMimic paper §3.3).

Every task (``algo/imagined_tasks.py``: tracking, and velocity commands on the velocity worlds) runs the same update:
rollouts of ``horizon`` steps from replay states of its worlds, its analytic reward and smooth termination, the SHAC
objective bootstrapped with its own critic, and the critic fitted on GAE(lambda) targets of the imagined transitions.
The task objectives are summed into one policy step; each task's gradient is clipped on its own (the tracking objective
trains the goal encoder and the decoder, the velocity objective the velocity encoder and, with
``velocity_decoder_gradient``, the decoder).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn

from stairs_from_flat_ground.algo.imagination import actor_objective, gae_targets
from stairs_from_flat_ground.algo.imagined_tasks import (
    ImaginedRollout,
    ImaginedTask,
    RolloutTerrain,
    TaskRewards,
    TrackingImagination,
    VelocityImagination,
    stack_contexts,
)
from stairs_from_flat_ground.algo.optim import MuonAdam
from stairs_from_flat_ground.algo.replay_buffer import ReplayBuffer
from stairs_from_flat_ground.core.sim_context import SimContextLayout
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.models.critic import Critic
from stairs_from_flat_ground.models.policy import Policy
from stairs_from_flat_ground.models.world_model import WorldModel
from stairs_from_flat_ground.tasks.terrain_sensing import TerrainSensing
from stairs_from_flat_ground.tasks.tracking import TrackingTask
from stairs_from_flat_ground.tasks.velocity import VelocityTask


@dataclass(frozen=True)
class PolicyTrainingCfg:
    batch_size: int = 2048
    """Tracking rollouts per update."""
    velocity_batch_size: int = 2048
    """Velocity rollouts per update (added to the tracking ones)."""
    horizon: int = 32
    """Steps of each imagined rollout (0.64 s)."""
    gamma: float = 0.99
    """Discount of the actor objective, the critic targets and the reset curriculum."""
    lam: float = 0.95
    """GAE lambda of the critic targets."""
    critic_epochs: int = 5
    """Passes over the imagined transitions per critic update..."""
    critic_minibatches: int = 4
    """... in this many minibatches each."""
    gradient_clip_value: float = 0.1
    """Element-wise gradient clip of the policy, after the norm clip (1.0)."""
    latent_alignment_weight: float = 0.1
    """Velocity task: weight of the MSE between the velocity latent and the (stop-gradient) tracking latent of the
    reference, on rollouts with reference commands."""
    velocity_decoder_gradient: float = 0.0
    """Share of the velocity objective's gradient that reaches the decoder: 0 = the decoder is trained by the tracking
    only (SuperMimic), 1 = by both objectives. Clipped to norm 1 on its own, then scaled and added to the tracking
    gradient. The latent alignment also reaches the decoder then, through the actions before the aligned steps."""
    ema_decay: float = 0.995
    """Polyak average of the policy (the one evaluated and deployed)."""
    hold_last_frame: bool = False
    """Imagined tracking rollouts that reach the clip's last frame go on with that frame held (SuperMimic): rewarded
    against it, no end of the rollout at the clip end, critic time-left feature 1. The simulator episodes still end at
    the clip end, so the world model never sees held data: holding is learned on its extrapolation (the transitions
    ``freeze`` mode with ``hold_end`` gives real held frames)."""
    hold_still: bool = True
    """With hold_last_frame: the held steps' reference body velocities are 0 (False: the last frame's velocities, as
    SuperMimic)."""
    clamp_value: bool = False
    """Bound the critic values at the actor's bootstrap and the critic targets by the largest discounted return,
    max step reward / (1 - gamma) (SuperMimic 133c0f0: the actor exploits an over-estimated bootstrap value)."""


class PolicyAverage:
    """Exponential moving average of the policy parameters and buffers (normalizers), capturable once initialized."""

    def __init__(self, policy: Policy, decay: float):
        self.module = copy.deepcopy(policy)
        self.module.requires_grad_(False)
        self.decay = decay
        self.initialized = False

    @torch.no_grad()
    def update(self, policy: Policy):
        averaged = list(self.module.parameters()) + list(self.module.buffers())
        live = [tensor.detach() for tensor in list(policy.parameters()) + list(policy.buffers())]
        if not self.initialized:  # host-side test: the first update runs eagerly, before any graph capture
            torch._foreach_copy_(averaged, live)
            self.initialized = True
        else:
            torch._foreach_lerp_(averaged, live, 1 - self.decay)


class PolicyTrainer:
    def __init__(
        self,
        cfg: PolicyTrainingCfg,
        policy: Policy,
        policy_average: PolicyAverage,
        policy_optimizer: MuonAdam,
        world_model: WorldModel,
        critic: Critic,
        critic_optimizer: torch.optim.Optimizer,
        buffer: ReplayBuffer,
        tracking: TrackingTask,
        layout: SimContextLayout,
        num_tracking_envs: int,
        velocity: VelocityTask | None = None,
        velocity_critic: Critic | None = None,
        velocity_critic_optimizer: torch.optim.Optimizer | None = None,
        terrain: TerrainSensing | None = None,
    ):
        """``terrain``: rollouts on the terrains of their replay worlds (height scans)."""
        self.cfg = cfg
        self.terrain = terrain
        self.policy = policy
        self.policy_average = policy_average
        self.policy_optimizer = policy_optimizer
        self.world_model = world_model
        self.buffer = buffer
        self.layout = layout
        self.observation = tracking.observation
        velocity_encoder_parameters = list(policy.velocity_encoder.parameters()) if velocity is not None else []
        self.tasks: list[ImaginedTask] = [
            TrackingImagination(
                tracking,
                policy,
                world_model,
                critic,
                critic_optimizer,
                cfg.batch_size,
                num_tracking_envs,
                cfg.gamma,
                cfg.hold_last_frame,
                cfg.hold_still,
                cfg.clamp_value,
                velocity_encoder_parameters,
                terrain,
            )
        ]
        if velocity is not None:
            self.tasks.append(
                VelocityImagination(
                    velocity,
                    tracking,
                    policy,
                    world_model,
                    velocity_critic,
                    velocity_critic_optimizer,
                    cfg.velocity_batch_size,
                    num_tracking_envs,
                    buffer.num_envs,
                    cfg.gamma,
                    cfg.clamp_value,
                    cfg.latent_alignment_weight,
                    terrain,
                    trains_decoder=cfg.velocity_decoder_gradient > 0,
                )
            )
        self.velocity_decoder: nn.Module | None = self.tasks[-1].decoder if velocity is not None else None
        """The decoder's tied copy that holds the velocity objective's gradients (None: frozen for it)."""
        self.skipped_updates = torch.zeros((), dtype=torch.long, device=buffer.device)
        """Policy updates skipped because of a non-finite gradient."""
        self._gae_targets = torch.compile(gae_targets)
        self._critic_loss = torch.compile(self._critic_loss_eager)

    @staticmethod
    def _critic_loss_eager(critic: Critic, critic_input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return ((critic(critic_input) - target) ** 2).mean()

    def _set_value_requires_grad(self, flag: bool):
        """The world model and the critics are fixed during the actor's backward pass."""
        self.world_model.requires_grad_(flag)
        for task in self.tasks:
            task.critic.requires_grad_(flag)

    # ------------------------------------------------------------------ update
    def update(self) -> dict[str, torch.Tensor]:
        """One policy step on the summed task objectives, then each task's critic. Logs (train_log.csv columns), per
        task with its prefix (none for tracking, ``vel_`` for velocity): actor loss ``pi_loss``, critic loss
        ``v_loss``, imagined reward per step normalized to [0, 1] ``imag_rew``, gradient norm ``pi_gradnorm``, imagined
        survival ``imag_survival``, and the task's extra logs (velocity: alignment error ``vel_align``)."""
        self._set_value_requires_grad(False)
        results = [self._imagine(task) for task in self.tasks]
        total_loss = results[0][0]
        for loss, _, _ in results[1:]:
            total_loss = total_loss + loss

        # Policy step, skipped without a host read when a gradient is not finite
        self.policy_optimizer.zero_grad(set_to_none=True)
        if self.velocity_decoder is not None:
            self.velocity_decoder.zero_grad(set_to_none=True)
        total_loss.backward()
        gradient_norms = [nn.utils.clip_grad_norm_(task.parameters, 1.0) for task in self.tasks]
        finite = torch.isfinite(gradient_norms[0])
        for gradient_norm in gradient_norms[1:]:
            finite = finite & torch.isfinite(gradient_norm)
        if self.velocity_decoder is not None:
            decoder_gradient_norm = nn.utils.clip_grad_norm_(self.velocity_decoder.parameters(), 1.0)
            finite = finite & torch.isfinite(decoder_gradient_norm)
            for parameter, tied in zip(
                self.policy.decoder.parameters(), self.velocity_decoder.parameters(), strict=True
            ):
                parameter.grad.add_(tied.grad, alpha=self.cfg.velocity_decoder_gradient)
        nn.utils.clip_grad_value_(self.policy.parameters(), self.cfg.gradient_clip_value)
        self.skipped_updates.add_((~finite).long())
        for parameter in self.policy.parameters():
            if parameter.grad is not None:
                parameter.grad.copy_(torch.where(finite, parameter.grad, 0.0))
        self.policy_optimizer.step(ok=finite)
        self.policy_average.update(self.policy)
        self._set_value_requires_grad(True)

        logs = {}
        for task, (_, task_logs, critic_data), gradient_norm in zip(self.tasks, results, gradient_norms, strict=True):
            task_logs["pi_gradnorm"] = gradient_norm.detach()
            task_logs["v_loss"] = self._fit_critic(task, *critic_data)
            logs |= {task.prefix + name: value for name, value in task_logs.items()}
        if self.velocity_decoder is not None:
            logs["vel_decoder_gradnorm"] = decoder_gradient_norm.detach()
        return logs

    def _imagine(self, task: ImaginedTask):
        """Imagined rollouts of ``task``: its loss (-objective + extra loss), logs and critic data (inputs of the states
        0 .. horizon, rewards, terminations)."""
        cfg = self.cfg
        starts = self.buffer.sample_starts(
            task.batch_size, self.policy.history_length, task.first_world, task.end_world
        )
        state, xi, frame = State.from_flat(starts.state), starts.xi, starts.frame
        previous_action, context = starts.previous_action, task.start_context(starts)
        xi_normalized = self.layout.normalize(xi)
        with torch.no_grad():
            observation_history = task.start_observation(starts)
        observation_history = self.observation.add_noise(observation_history)
        terrain = None
        if self.terrain is not None:
            terrain = RolloutTerrain(starts.terrain_origin, self.terrain.draw_errors(task.batch_size))
        rollout = ImaginedRollout([state], [frame], [context], [], [], [], xi_normalized, terrain)
        for _ in range(cfg.horizon):
            rollout.previous_actions.append(previous_action)
            state, previous_action, observation_history, frame, context, extras = task.step(
                state, observation_history, previous_action, frame, xi, xi_normalized, context, terrain
            )
            rollout.states.append(state)
            rollout.actions.append(previous_action)
            rollout.frames.append(frame)
            rollout.contexts.append(context)
            rollout.extras.append(extras)
        rewards: TaskRewards = task.rewards(rollout)
        terrain_origin = terrain.origin if terrain is not None else None
        bootstrap_value = _bounded(
            task.critic(task.critic_input(state, frame, context, xi_normalized, terrain_origin)), task.value_max
        )
        objective, alive, survival = actor_objective(rewards.reward, rewards.termination, bootstrap_value, cfg.gamma)
        objective_loss = -objective.mean()
        extra_loss, extra_logs = task.extra_loss(rollout)
        imagined_reward = (alive * rewards.reward).detach().sum(0) / rewards.rewarded_steps / task.max_step_reward
        logs = {
            "pi_loss": objective_loss.detach(),
            "imag_rew": imagined_reward.mean(),
            "imag_survival": survival.mean().detach(),
            **extra_logs,
        }
        with torch.no_grad():  # critic data: the states 0 .. horizon
            horizon_batch = (cfg.horizon + 1, task.batch_size)
            critic_input = task.critic_input(
                State.stack([s.detach() for s in rollout.states], 0).merge_leading_dims(),
                torch.stack(rollout.frames).flatten(),
                stack_contexts(rollout.contexts),
                xi_normalized.unsqueeze(0).expand(cfg.horizon + 1, -1, -1).flatten(0, 1),
                terrain.expanded_origin(cfg.horizon + 1) if terrain is not None else None,
            ).view(*horizon_batch, -1)
        critic_data = (critic_input, rewards.critic_reward, rewards.termination.detach())
        return objective_loss + extra_loss, logs, critic_data

    def _fit_critic(
        self, task: ImaginedTask, critic_input: torch.Tensor, reward: torch.Tensor, termination: torch.Tensor
    ) -> torch.Tensor:
        """GAE(lambda) targets over the imagined transitions (bounded by the task's value_max if not None), then
        critic_epochs x critic_minibatches steps. critic_input: (horizon + 1, batch, dim); reward, termination:
        (horizon, batch)."""
        cfg, critic, optimizer = self.cfg, task.critic, task.critic_optimizer
        critic.input_normalizer.update(critic_input)
        with torch.no_grad():
            targets = self._gae_targets(critic(critic_input), reward, termination, cfg.gamma, cfg.lam)
            targets = _bounded(targets, task.value_max)
        inputs, targets = critic_input[:-1].reshape(-1, critic_input.shape[-1]), targets.reshape(-1)
        num_samples = inputs.shape[0]
        minibatch_size = num_samples // cfg.critic_minibatches
        loss = torch.zeros((), device=inputs.device)
        for _ in range(cfg.critic_epochs):
            permutation = torch.randperm(num_samples, device=inputs.device)
            for minibatch in range(cfg.critic_minibatches):
                index = permutation[minibatch * minibatch_size : (minibatch + 1) * minibatch_size]
                loss = self._critic_loss(critic, inputs[index], targets[index])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                optimizer.step()
        return loss.detach()


def _bounded(value: torch.Tensor, value_max: float | None) -> torch.Tensor:
    """``value`` clamped from above at ``value_max`` (None: unchanged, bitwise)."""
    return value if value_max is None else value.clamp(max=value_max)
