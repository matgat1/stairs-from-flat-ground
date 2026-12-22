"""Simulator data collection: one control step of every world (observe, act with exploration noise, step, store,
end the finished episodes), captured as one CUDA graph after a few eager warm-up steps."""

from __future__ import annotations

import torch

from stairs_from_flat_ground.algo.cuda_graph import GraphedStep
from stairs_from_flat_ground.algo.replay_buffer import ReplayBuffer
from stairs_from_flat_ground.algo.world_model_trainer import WorldModelTrainer
from stairs_from_flat_ground.models.policy import Policy
from stairs_from_flat_ground.sim.environment import MimicEnvironment
from stairs_from_flat_ground.tasks.tracking import MAX_STEP_REWARD


class Collector:
    def __init__(
        self,
        environment: MimicEnvironment,
        policy: Policy,
        buffer: ReplayBuffer,
        world_model_trainer: WorldModelTrainer,
        action_noise: float,
        log=print,
    ):
        self.environment = environment
        self.policy = policy
        self.buffer = buffer
        self.world_model_trainer = world_model_trainer
        self.action_noise = action_noise
        self.observation_history = torch.zeros(
            environment.num_envs, policy.history_length, environment.observation.dim, device=environment.device
        )
        """(num_envs, history_length, observation_dim) last observations of each world, newest last."""
        self._graphed_step = GraphedStep(environment.simulator, self._step, "collection", log)

    @torch.no_grad()
    def _act(self, observation_history: torch.Tensor, observation: torch.Tensor) -> torch.Tensor:
        """Policy action with exploration noise; also updates the policy input normalizers."""
        environment, policy = self.environment, self.policy
        goal = environment.tracking.policy_goal(environment.frame, environment.simulator.read_state())
        policy.observation_normalizer.update(observation)
        if environment.velocity is None:
            policy.goal_normalizer.update(goal)
            action = policy(observation_history, goal)
        else:
            # The goal normalizer sees the tracking worlds only (velocity worlds hold their frame at the clip end)
            policy.goal_normalizer.update(goal[: environment.num_tracking_envs])
            scan = None
            if environment.terrain_sensing is not None:  # the velocity encoder's scan (and the decoder's)
                scan = environment.policy_scan()
                # Statistics of the velocity worlds only, with decoder_scan too
                policy.scan_normalizer.update(scan[environment.num_tracking_envs :])
            action = policy.forward_mixed(
                observation_history, goal, environment.command, environment.is_velocity_world, scan
            )
        return torch.clamp(action + self.action_noise * torch.randn_like(action), -20, 20)

    @torch.no_grad()
    def _step(self) -> dict[str, torch.Tensor]:
        environment = self.environment
        observation = environment.observe()
        # A new episode starts its history with copies of its first observation
        is_first_step = (environment.episode_step == 0)[:, None, None]
        shifted = torch.cat((self.observation_history[:, 1:], observation.unsqueeze(1)), 1)
        history = torch.where(is_first_step, observation.unsqueeze(1).expand_as(shifted), shifted)
        action = self._act(history, observation)
        transition = environment.step(action)
        self.buffer.add(transition)
        self.world_model_trainer.update_normalizers(
            transition.state,
            transition.next_state,
            transition.action,
            transition.previous_action,
            transition.xi,
            transition.terrain_origin,
        )
        self.observation_history.copy_(history)
        num_tracking = environment.num_tracking_envs
        statistics = {"sim_rew": transition.reward[:num_tracking].mean() / MAX_STEP_REWARD}
        if environment.velocity is not None:
            velocity = environment.velocity
            lin_vel_error, yaw_rate_error = velocity.tracking_errors(
                transition.next_state.select(slice(num_tracking, None)), transition.command[num_tracking:]
            )
            statistics["vel_sim_rew"] = transition.reward[num_tracking:].mean() / velocity.cfg.max_step_reward
            statistics["vel_err_lin"] = lin_vel_error.norm(dim=-1).mean()
            statistics["vel_err_yaw"] = yaw_rate_error.abs().mean()
        return statistics | environment.end_episodes(transition)

    def step(self) -> dict[str, torch.Tensor]:
        """One collection step of every world. Returns device scalars (no host sync): the mean rewards normalized to
        [0, 1] ``sim_rew`` (tracking worlds) and ``vel_sim_rew``, the mean command errors of the velocity worlds
        ``vel_err_lin`` [m/s] and ``vel_err_yaw`` [rad/s], and the sums of ``MimicEnvironment.end_episodes``."""
        statistics = self._graphed_step()
        self.buffer.advance_host()
        return statistics
