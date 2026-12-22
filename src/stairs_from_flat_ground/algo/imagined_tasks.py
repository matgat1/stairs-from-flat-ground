"""What each task brings to the imagined rollouts of the policy update: how the policy acts, the reward, the
termination, the critic input and any extra loss. ``PolicyTrainer`` runs the same rollout, objective and critic fit for
every task (``ImaginedTask``).

Rollout layout: step t (0 .. horizon - 1) goes from state s_t, frame f_t and task context c_t (the goal, or the
command) to s_{t+1}, f_{t+1}, c_{t+1} with action a_t; ``ImaginedRollout`` keeps s, f, c for t = 0 .. horizon and the
actions a_t with the previous actions a_{t-1}.

On a terrain (``RolloutTerrain``), every imagined step recomputes the height scans of the imagined state from the
height map: the exact scan for the world model and the velocity critic, the deployed (noisy) one for the velocity
encoder (and the decoder with ``policy.decoder_scan``), with the scan errors of the rollout.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stairs_from_flat_ground.algo.imagination import clip_end_masks
from stairs_from_flat_ground.algo.replay_buffer import ImaginationStarts
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.models.critic import Critic
from stairs_from_flat_ground.models.layers import tied_copy
from stairs_from_flat_ground.models.policy import Policy
from stairs_from_flat_ground.models.world_model import WorldModel
from stairs_from_flat_ground.tasks.terrain_sensing import ScanErrors, TerrainSensing
from stairs_from_flat_ground.tasks.tracking import MAX_STEP_REWARD, TrackingTask
from stairs_from_flat_ground.tasks.velocity import VelocityTask

Context = tuple[torch.Tensor, ...]
"""Task inputs that change along a rollout: (goal,) for tracking, (command, from_reference) for velocity."""


@dataclass
class RolloutTerrain:
    """Terrain of the rollouts of a batch (constant along a rollout)."""

    origin: torch.Tensor
    """(batch, 3) world position the states are relative to."""
    scan_errors: ScanErrors
    """Errors of the policy's scan, drawn per rollout (as per episode in the simulator)."""

    def expanded_origin(self, num_steps: int) -> torch.Tensor:
        """(num_steps x batch, 3) the origins of ``num_steps`` stacked steps (flattened step-major)."""
        return self.origin.unsqueeze(0).expand(num_steps, -1, -1).flatten(0, 1)


@dataclass
class ImaginedRollout:
    """One imagined rollout of a batch. Lists over t = 0 .. horizon (states, frames, contexts) or t = 0 .. horizon - 1
    (actions, previous_actions, extras)."""

    states: list[State]
    frames: list[torch.Tensor]
    contexts: list[Context]
    actions: list[torch.Tensor]
    previous_actions: list[torch.Tensor]
    extras: list[tuple[torch.Tensor, ...]]
    """Per step values the task's extra loss needs (velocity: latent, alignment target, alignment mask)."""
    xi_normalized: torch.Tensor
    terrain: RolloutTerrain | None = None

    @property
    def horizon(self) -> int:
        return len(self.actions)

    def stacked_transitions(self) -> tuple[State, torch.Tensor, torch.Tensor, torch.Tensor]:
        """States s_1 .. s_H, frames f_1 .. f_H, actions and previous actions, flattened to (horizon x batch, ...)."""
        return (
            State.stack(self.states[1:], 0).merge_leading_dims(),
            torch.stack(self.frames[1:]).flatten(),
            torch.stack(self.actions).flatten(0, 1),
            torch.stack(self.previous_actions).flatten(0, 1),
        )


@dataclass
class TaskRewards:
    """(horizon, batch) rewards of the imagined transitions and what the objective and the critic need of them."""

    reward: torch.Tensor
    termination: torch.Tensor
    """Termination probability of each transition (differentiable)."""
    critic_reward: torch.Tensor
    """Detached rewards of the critic targets."""
    rewarded_steps: torch.Tensor | float
    """(batch,) or a number: rewarded transitions per rollout (normalization of the logged imagined reward)."""


class ImaginedTask:
    """Interface of a task in the policy update; ``prefix`` names its logs (``imag_rew`` -> ``vel_imag_rew``)."""

    prefix: str
    batch_size: int
    first_world: int
    end_world: int
    """Rollouts start from replay states of the worlds first_world .. end_world - 1."""
    critic: Critic
    critic_optimizer: torch.optim.Optimizer
    value_max: float | None
    """Bound of the critic values (None: unbounded)."""
    max_step_reward: float
    parameters: list[torch.nn.Parameter]
    """Policy parameters the task's objective trains (gradient norm clipped per task)."""

    def start_observation(self, starts: ImaginationStarts) -> torch.Tensor:
        """Noise-free observations (batch, history_length, dim) of the start's history."""
        raise NotImplementedError

    def start_context(self, starts: ImaginationStarts) -> Context:
        raise NotImplementedError

    def step(
        self, state, observation_history, previous_action, frame, xi, xi_normalized, context: Context,
        terrain: RolloutTerrain | None,
    ):  # fmt: skip
        """One imagined step: (next state, action, next observation history, next frame, next context, extras)."""
        raise NotImplementedError

    def rewards(self, rollout: ImaginedRollout) -> TaskRewards:
        raise NotImplementedError

    def critic_input(
        self, states: State, frames: torch.Tensor, contexts: Context, xi_normalized: torch.Tensor,
        terrain_origin: torch.Tensor | None,
    ):  # fmt: skip
        """Critic input of states (..., ) with their frames, contexts, xi and terrain origins (..., 3)."""
        raise NotImplementedError

    def extra_loss(self, rollout: ImaginedRollout) -> tuple[torch.Tensor | float, dict[str, torch.Tensor]]:
        """Loss added to the task's objective and its logs (without prefix)."""
        return 0.0, {}


def _next_frame(tracking: TrackingTask, frame: torch.Tensor) -> torch.Tensor:
    """Reference frame of the next imagined step, held at the clip's last frame."""
    return torch.minimum(frame + 1, tracking.motion.clip_end_of(frame))


def _terrain_inputs(terrain: RolloutTerrain | None) -> tuple[torch.Tensor | None, ...]:
    """Tensors of ``terrain`` for a compiled step: origin, position and yaw errors of the policy's scan."""
    if terrain is None:
        return None, None, None
    return terrain.origin, terrain.scan_errors.position, terrain.scan_errors.yaw


def stack_contexts(contexts: list[Context]) -> Context:
    """Contexts of t = 0 .. horizon stacked and flattened to ((horizon + 1) x batch, ...)."""
    return tuple(torch.stack(parts).flatten(0, 1) for parts in zip(*contexts, strict=True))


class TrackingImagination(ImaginedTask):
    """Motion tracking: the goal encoder and the decoder act; the reward is the tracking reward against the reference
    frame after the step. A rollout reaching its clip's last frame stops there, or goes on with that frame held
    (``hold_last_frame``)."""

    prefix = ""

    def __init__(
        self,
        tracking: TrackingTask,
        policy: Policy,
        world_model: WorldModel,
        critic: Critic,
        critic_optimizer: torch.optim.Optimizer,
        batch_size: int,
        num_tracking_envs: int,
        gamma: float,
        hold_last_frame: bool,
        hold_still: bool,
        clamp_value: bool,
        velocity_encoder_parameters: list[torch.nn.Parameter],
        terrain: TerrainSensing | None = None,
    ):
        self.tracking, self.policy, self.world_model = tracking, policy, world_model
        self.terrain = terrain
        self.critic, self.critic_optimizer = critic, critic_optimizer
        self.batch_size, self.first_world, self.end_world = batch_size, 0, num_tracking_envs
        self.gamma, self.hold_last_frame, self.hold_still = gamma, hold_last_frame, hold_still
        self.max_step_reward = MAX_STEP_REWARD
        self.value_max = tracking.max_training_step_reward / (1 - gamma) if clamp_value else None
        # Everything but the velocity encoder: the goal encoder and the decoder
        self.parameters = [p for p in policy.parameters() if all(p is not q for q in velocity_encoder_parameters)]
        self._step = torch.compile(self._step_eager)
        self._reward = torch.compile(self._reward_eager)
        self._critic_input = torch.compile(self._critic_input_eager)

    def start_observation(self, starts: ImaginationStarts) -> torch.Tensor:
        return self.tracking.compute_observation(
            State.from_flat(starts.history_state),
            starts.history_previous_action,
            starts.history_xi,
            starts.history_frame,
        )

    def start_context(self, starts: ImaginationStarts) -> Context:
        return (self.tracking.policy_goal(starts.frame, State.from_flat(starts.state)),)

    def _step_eager(
        self, state, observation_history, previous_action, frame, xi, xi_normalized, goal, terrain_origin,
        scan_position_error, scan_yaw_error,
    ):  # fmt: skip
        tracking = self.tracking
        policy_scan = None
        if self.policy.decoder_scan:
            errors = ScanErrors(scan_position_error, scan_yaw_error)
            policy_scan = self.terrain.noisy_scan(state, terrain_origin, errors)
        action = self.policy(observation_history, goal, policy_scan)
        exact_scan = self.terrain.scan(state, terrain_origin) if self.terrain is not None else None
        next_state = self.world_model.step(state, action, previous_action, xi_normalized, exact_scan)
        next_frame = _next_frame(tracking, frame)
        observation = tracking.observation.add_noise(tracking.compute_observation(next_state, action, xi, next_frame))
        observation_history = torch.cat((observation_history[:, 1:], observation.unsqueeze(1)), 1)
        return next_state, action, observation_history, next_frame, tracking.policy_goal(next_frame, next_state)

    def step(
        self, state, observation_history, previous_action, frame, xi, xi_normalized, context: Context,
        terrain: RolloutTerrain | None,
    ):  # fmt: skip
        terrain_inputs = _terrain_inputs(terrain)
        next_state, action, observation_history, next_frame, goal = self._step(
            state, observation_history, previous_action, frame, xi, xi_normalized, context[0], *terrain_inputs
        )
        return next_state, action, observation_history, next_frame, (goal,), ()

    def _reward_eager(self, state, frame, action, previous_action, reference_still):
        reward = self.tracking.reward(state, frame, action, previous_action, reference_still=reference_still)
        return reward, self.tracking.soft_termination(state, frame)

    def rewards(self, rollout: ImaginedRollout) -> TaskRewards:
        horizon, first_frame = rollout.horizon, rollout.frames[0]
        # Transition t reaches the clip's last frame (clip_ended) or starts from it (padding: frame held)
        clip_end = self.tracking.motion.clip_end_of(first_frame)
        clip_ended, padding = clip_end_masks(first_frame, clip_end, horizon)
        reference_still = padding.bool().flatten() if self.hold_last_frame and self.hold_still else None
        reward, termination = self._reward(*rollout.stacked_transitions(), reference_still)
        reward, termination = reward.view(horizon, -1), termination.view(horizon, -1)
        if self.hold_last_frame:
            # The rollout goes on with the last frame held: every step is rewarded
            return TaskRewards(
                reward, termination, reward.detach(), torch.full_like(first_frame, horizon, dtype=torch.float32)
            )
        # The transition that reaches the clip's last frame ends the rollout like a termination; padding steps
        # (starting at the last frame) carry no reward in the critic targets
        termination = 1 - (1 - termination) * (1 - clip_ended)
        rewarded_steps = torch.clamp(clip_end - first_frame, max=horizon).float()
        return TaskRewards(reward, termination, reward.detach() * (1 - padding), rewarded_steps)

    def _critic_input_eager(self, state, frame, xi_normalized, goal):
        return self.tracking.critic_input(
            state, frame, xi_normalized, goal, self.gamma, hold_last_frame=self.hold_last_frame
        )

    def critic_input(
        self, states: State, frames: torch.Tensor, contexts: Context, xi_normalized: torch.Tensor,
        terrain_origin: torch.Tensor | None,
    ):  # fmt: skip
        # The tracking worlds stand on flat ground at their origin's height: the base z is the height above it
        return self._critic_input(states, frames, xi_normalized, contexts[0])


class VelocityImagination(ImaginedTask):
    """Velocity commands: the velocity encoder acts through the decoder with frozen weights (the velocity return trains
    the velocity encoder only) or, with ``trains_decoder``, through ``decoder``, a tied copy of the policy's one whose
    gradients PolicyTrainer adds to the tracking ones. The reward of a step uses the command before it. A reference
    command follows the clip's frame pointer (it stops at the clip end), a random one is held. Extra loss: the latent
    alignment to the (stop-gradient) tracking latent of the reference, on the steps with a reference command."""

    prefix = "vel_"

    def __init__(
        self,
        velocity: VelocityTask,
        tracking: TrackingTask,
        policy: Policy,
        world_model: WorldModel,
        critic: Critic,
        critic_optimizer: torch.optim.Optimizer,
        batch_size: int,
        num_tracking_envs: int,
        num_envs: int,
        gamma: float,
        clamp_value: bool,
        latent_alignment_weight: float,
        terrain: TerrainSensing | None = None,
        trains_decoder: bool = False,
    ):
        self.velocity, self.tracking, self.policy, self.world_model = velocity, tracking, policy, world_model
        self.terrain = terrain
        self.critic, self.critic_optimizer = critic, critic_optimizer
        self.batch_size, self.first_world, self.end_world = batch_size, num_tracking_envs, num_envs
        self.max_step_reward = velocity.cfg.max_step_reward
        self.value_max = velocity.cfg.max_step_reward / (1 - gamma) if clamp_value else None
        self.latent_alignment_weight = latent_alignment_weight
        self.parameters = list(policy.velocity_encoder.parameters())
        self.decoder = tied_copy(policy.decoder) if trains_decoder else None
        self._step = torch.compile(self._step_eager)
        self._reward = torch.compile(self._reward_eager)
        self._critic_input = torch.compile(self._critic_input_eager)

    def start_observation(self, starts: ImaginationStarts) -> torch.Tensor:
        return self.velocity.compute_observation(
            State.from_flat(starts.history_state), starts.history_previous_action, starts.history_xi
        )

    def start_context(self, starts: ImaginationStarts) -> Context:
        return starts.command, starts.command_from_reference

    def _step_eager(
        self, state, observation_history, previous_action, frame, xi, xi_normalized, command, from_reference,
        terrain_origin, scan_position_error, scan_yaw_error,
    ):  # fmt: skip
        velocity = self.velocity
        exact_scan = policy_scan = None
        if self.terrain is not None:
            exact_scan = self.terrain.scan(state, terrain_origin)
            errors = ScanErrors(scan_position_error, scan_yaw_error)
            policy_scan = self.terrain.noisy_scan(state, terrain_origin, errors)
        action, latent = self.policy.forward_velocity(
            observation_history, command, frozen_decoder=self.decoder is None, scan=policy_scan, decoder=self.decoder
        )
        next_state = self.world_model.step(state, action, previous_action, xi_normalized, exact_scan)
        next_frame = _next_frame(self.tracking, frame)
        observation = self.tracking.observation.add_noise(velocity.compute_observation(next_state, action, xi))
        observation_history = torch.cat((observation_history[:, 1:], observation.unsqueeze(1)), 1)
        next_command = torch.where(from_reference.unsqueeze(-1), velocity.reference_command[next_frame], command)
        return next_state, action, latent, observation_history, next_frame, next_command

    def step(
        self, state, observation_history, previous_action, frame, xi, xi_normalized, context: Context,
        terrain: RolloutTerrain | None,
    ):  # fmt: skip
        command, from_reference = context
        with torch.no_grad():  # alignment target: the tracking latent of the reference at the same step
            # (base position error 0: the latent of the robot on its reference)
            target_latent = self.policy.encode_goal(self.tracking.policy_goal(frame, None))
        # Aligned steps: reference command, frame pointer not yet held at the clip end
        aligned = (from_reference & ~self.velocity.at_clip_end(frame)).float()
        next_state, action, latent, observation_history, next_frame, next_command = self._step(
            state,
            observation_history,
            previous_action,
            frame,
            xi,
            xi_normalized,
            command,
            from_reference,
            *_terrain_inputs(terrain),
        )
        context = (next_command, from_reference)
        return next_state, action, observation_history, next_frame, context, (latent, target_latent, aligned)

    def _reward_eager(self, state, action, previous_action, command, base_height, terrain_origin):
        reward = self.velocity.reward(state, action, previous_action, command, terrain_origin)
        return reward, self.velocity.soft_fall(state, base_height)

    def rewards(self, rollout: ImaginedRollout) -> TaskRewards:
        horizon = rollout.horizon
        states, _, actions, previous_actions = rollout.stacked_transitions()
        commands = torch.stack([context[0] for context in rollout.contexts[:-1]]).flatten(0, 1)  # before each step
        base_height = terrain_origin = None  # flat ground: the base z
        if rollout.terrain is not None:
            terrain_origin = rollout.terrain.expanded_origin(horizon)
            base_height = self.terrain.base_height(states, terrain_origin)
        reward, termination = self._reward(states, actions, previous_actions, commands, base_height, terrain_origin)
        reward, termination = reward.view(horizon, -1), termination.view(horizon, -1)
        return TaskRewards(reward, termination, reward.detach(), horizon)

    def _critic_input_eager(self, state, command, from_reference, xi_normalized, terrain_origin):
        scan = self.terrain.scan(state, terrain_origin) if self.terrain is not None else None
        return self.velocity.critic_input(state, command, from_reference, xi_normalized, scan)

    def critic_input(
        self, states: State, frames: torch.Tensor, contexts: Context, xi_normalized: torch.Tensor,
        terrain_origin: torch.Tensor | None,
    ):  # fmt: skip
        return self._critic_input(states, *contexts, xi_normalized, terrain_origin)

    def extra_loss(self, rollout: ImaginedRollout) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        latents, target_latents, aligned = (torch.stack(parts) for parts in zip(*rollout.extras, strict=True))
        alignment = ((latents - target_latents) ** 2).mean(-1)  # (horizon, batch)
        alignment = (alignment * aligned).sum() / aligned.sum().clamp(min=1)
        return self.latent_alignment_weight * alignment, {"align": alignment.detach()}
