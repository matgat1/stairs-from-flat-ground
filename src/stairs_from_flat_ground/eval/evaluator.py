"""Checkpoint evaluation (SuperMimic paper Appendix F.1) on every clip of the reference library.

Each clip plays once from its first frame (``repeats`` times with randomization), nominal model by default: friction 1,
no domain randomization, no observation noise. A clip fails if its rollout triggers the training termination. The
normalized return is the reward sum divided by its maximum (number of transitions x MAX_STEP_REWARD).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from stairs_from_flat_ground.components import Components
from stairs_from_flat_ground.core.rotations import mat_to_quat
from stairs_from_flat_ground.models.policy import Policy
from stairs_from_flat_ground.sim.environment import MimicEnvironment
from stairs_from_flat_ground.tasks.tracking import MAX_STEP_REWARD


@dataclass
class EvaluationResult:
    normalized_return: float
    """Mean over the rollouts of the normalized return."""
    frame_weighted_return: float
    """Total reward over the total maximum: long clips weigh more."""
    num_failed: int
    """Failed rollouts."""
    failed_clips: list[str]
    """Clips with at least one failed rollout."""
    per_clip_return: dict[str, float] = field(default_factory=dict)
    per_clip_failure_rate: dict[str, float] = field(default_factory=dict)
    """Clips with failures only."""
    per_clip_strikes: dict[str, float] = field(default_factory=dict)
    """Mean foot strikes per rollout of each clip (with ``strike_force``): a foot running into a vertical face of the
    terrain, counted as in ``eval.stairs_evaluator``, while the rollout is alive."""


class Evaluator:
    def __init__(
        self, components: Components, randomize: bool = False, repeats: int = 1, strike_force: float | None = None
    ):
        """``randomize``: evaluate under the run's training randomization and observation noise (exact starts).
        ``strike_force``: count the foot strikes (stumble force above this many robot weights, stumble ratio 2 as in
        the stairs evaluation); None: off."""
        self.strike_force = strike_force
        self.components = components
        self.motion = motion = components.motion
        self.repeats = repeats
        self.num_rollouts = motion.num_clips * repeats
        self.clip_of_rollout = torch.arange(self.num_rollouts, device=components.cfg.device) % motion.num_clips
        components.tracking.compile()
        self.environment = MimicEnvironment(
            components.robot,
            self.num_rollouts,
            components.tracking,
            components.observation,
            components.layout,
            components.cfg.device,
            curriculum=None,
            randomize=randomize,
            reset_noise=None,
            terrain=components.tracking_terrain(),
            stumble_ratio=2.0 if strike_force is not None else None,
        )

    @torch.no_grad()
    def evaluate(
        self,
        policy: Policy,
        record_path: str | None = None,
        on_step: Callable[[MimicEnvironment, torch.Tensor, torch.Tensor], None] | None = None,
    ) -> EvaluationResult:
        """Roll ``policy`` out on every clip; ``record_path``: also save the trajectories (npz, for rendering).
        ``on_step(environment, alive, frame)``: called after each step, with the rollouts alive before it (num_rollouts,
        bool) and the frames they tracked before it (num_rollouts,); for analyses that record more than the
        trajectory."""
        environment, motion, tracking = self.environment, self.motion, self.components.tracking
        policy.eval()
        environment.evaluation_done.fill_(False)
        environment.evaluation_failed.fill_(False)
        first_frame = motion.clip_start[self.clip_of_rollout]
        environment.reset(torch.ones_like(environment.evaluation_done), first_frame)
        clip_end = motion.clip_end[self.clip_of_rollout]
        total_reward = torch.zeros(self.num_rollouts, device=first_frame.device)
        strikes = torch.zeros(self.num_rollouts, device=first_frame.device)
        striking = torch.zeros(self.num_rollouts, dtype=torch.bool, device=first_frame.device)
        history = None
        trajectory = {"base_pos": [], "base_quat": [], "joint_pos": [], "frame": [], "alive": []}
        while not bool(environment.evaluation_done.all()):
            observation = environment.observe()
            if history is None:  # the first history holds copies of the first observation
                history = observation.unsqueeze(1).repeat(1, policy.history_length, 1)
            else:
                history = torch.cat((history[:, 1:], observation.unsqueeze(1)), 1)
            goal = tracking.policy_goal(environment.frame, environment.simulator.read_state())
            scan = environment.policy_scan() if policy.decoder_scan else None
            action = policy(history, goal, scan)
            alive = ~environment.evaluation_done.clone()
            if record_path is not None:
                state = environment.simulator.read_state()
                trajectory["base_pos"].append(state.base_pos.cpu())
                trajectory["base_quat"].append(mat_to_quat(state.base_rot).cpu())
                trajectory["joint_pos"].append(state.joint_pos.cpu())
                trajectory["frame"].append(environment.frame.cpu())
                trajectory["alive"].append(alive.cpu())
            frame = environment.frame.clone() if on_step is not None else None
            transition = environment.step(action)
            if on_step is not None:
                on_step(environment, alive, frame)
            total_reward += torch.where(alive, transition.reward, 0.0)
            if self.strike_force is not None:
                now_striking = environment.simulator.foot_stumble.sum(-1) > self.strike_force
                strikes += (alive & now_striking & ~striking).float()
                striking = now_striking
            # Finished clips keep stepping with their frame held, so that frame + 1 stays in the clip
            environment.frame.copy_(torch.minimum(environment.frame, clip_end - 1))
        if record_path is not None:
            self._save_trajectory(record_path, trajectory)
        return self._result(total_reward, strikes)

    def _result(self, total_reward: torch.Tensor, strikes: torch.Tensor) -> EvaluationResult:
        motion, repeats = self.motion, self.repeats
        num_transitions = (motion.clip_length[self.clip_of_rollout] - 1).float()
        normalized = total_reward / (num_transitions * MAX_STEP_REWARD)
        per_clip_return = normalized.view(repeats, motion.num_clips).mean(0)
        failed = self.environment.evaluation_failed
        per_clip_failure = failed.view(repeats, motion.num_clips).float().mean(0)
        names = motion.clip_names
        return EvaluationResult(
            normalized_return=normalized.mean().item(),
            frame_weighted_return=(total_reward.sum() / (num_transitions.sum() * MAX_STEP_REWARD)).item(),
            num_failed=int(failed.sum().item()),
            failed_clips=[names[i] for i in (per_clip_failure > 0).nonzero().flatten().tolist()],
            per_clip_return={names[i]: round(per_clip_return[i].item(), 4) for i in range(motion.num_clips)},
            per_clip_failure_rate={
                names[i]: round(per_clip_failure[i].item(), 3)
                for i in range(motion.num_clips)
                if per_clip_failure[i] > 0
            },
            per_clip_strikes=(
                {names[i]: round(value, 3) for i, value in enumerate(strikes.view(repeats, -1).mean(0).tolist())}
                if self.strike_force is not None
                else {}
            ),
        )

    def _save_trajectory(self, path: str, trajectory: dict[str, list[torch.Tensor]]):
        motion = self.motion
        np.savez_compressed(
            path,
            robot=np.array(self.components.robot.name),
            clip_names=np.array(motion.clip_names),
            **{name: torch.stack(values).numpy() for name, values in trajectory.items()},
            reference_base_pos=motion.base_pos.cpu().numpy(),
            reference_base_rot=motion.base_rot.cpu().numpy(),
            reference_joint_pos=motion.joint_pos.cpu().numpy(),
            clip_start=motion.clip_start.cpu().numpy(),
            clip_length=motion.clip_length.cpu().numpy(),
        )
