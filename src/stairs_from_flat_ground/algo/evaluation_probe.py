"""Evaluation-guided reset allocation (BlinkMimic's eprobe).

The return-based reset curriculum learns from training episodes (randomized, starting anywhere): it misses the failures
that only happen when the robot arrives at a passage with drift accumulated from earlier in the clip, which is what the
evaluation measures. Every ``every`` iterations from ``start``, a separate simulator in evaluation conditions (nominal
model, no noise) runs the averaged policy over every clip: one world per ``tile`` frames, started a random ``lead`` of
200-450 frames before its tile. The first failure of each world is counted in its bin (counts decay by ``decay`` per
sweep), and a share ``share`` of the training resets goes to the ``window`` bins before the failures.

One sweep step is captured as a CUDA graph and replayed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from stairs_from_flat_ground.algo.cuda_graph import GraphedStep
from stairs_from_flat_ground.algo.reset_curriculum import ResetCurriculum
from stairs_from_flat_ground.core.sim_context import SimContextLayout
from stairs_from_flat_ground.models.policy import Policy
from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.sim.environment import MimicEnvironment
from stairs_from_flat_ground.sim.terrain import TerrainCfg
from stairs_from_flat_ground.tasks.observation import ProprioceptiveObservation
from stairs_from_flat_ground.tasks.tracking import TrackingTask


@dataclass(frozen=True)
class EvaluationProbeCfg:
    share: float = 0.15
    """Share of the training resets sent before the probe's failures; 0: no probe."""
    tile: int = 300
    """Frames covered by each probe world."""
    lead_range: tuple[int, int] = (200, 450)
    """A probe world starts a random lead (frames, inclusive range, one draw per sweep) before its tile."""
    every: int = 250
    """Iterations between two sweeps."""
    start: int = 1000
    """First sweep (before it, nearly every probe fails and the focus would be uniform)."""
    window: int = 10
    """Bins (1 s each) before a failure that receive the focus resets."""
    decay: float = 0.7
    """Per-sweep decay of the failure counts."""


class EvaluationProbe:
    def __init__(
        self,
        cfg: EvaluationProbeCfg,
        robot: RobotCfg,
        tracking: TrackingTask,
        observation: ProprioceptiveObservation,
        layout: SimContextLayout,
        policy: Policy,
        curriculum: ResetCurriculum,
        device: str,
        log=print,
        terrain: TerrainCfg | None = None,
    ):
        """``policy``: the averaged policy (the one evaluated), read at every sweep. ``terrain``: the scenes of the
        clips on terrain (required by such clips and by a decoder with a scan)."""
        self.cfg = cfg
        self.motion = motion = tracking.motion
        self.tracking = tracking
        self.policy = policy
        self.curriculum = curriculum
        self.log = log
        self.tile_start = torch.cat(
            [
                torch.arange(int(motion.clip_start[clip]), int(motion.clip_end[clip]) - 1, cfg.tile)
                for clip in range(motion.num_clips)
            ]
        ).to(device)
        """(num_probes,) first frame of each probe's tile."""
        num_probes = len(self.tile_start)
        self.environment = MimicEnvironment(
            robot,
            num_probes,
            tracking,
            observation,
            layout,
            device,
            curriculum=None,
            randomize=False,
            reset_noise=None,
            terrain=terrain,
        )
        self.failure_count = torch.zeros(motion.num_bins, device=device)
        """(num_bins,) decayed counts of first failures per bin."""
        next_bin = torch.arange(motion.num_bins, device=device) + 1
        same_clip = (next_bin < motion.num_bins) & (
            motion.bin_clip[next_bin.clamp(max=motion.num_bins - 1)] == motion.bin_clip
        )
        self.next_bin = torch.where(same_clip, next_bin, next_bin - 1)
        """(num_bins,) the next bin of the same clip (itself for a clip's last bin)."""
        # Static tensors of the captured sweep step
        self.observation_history = torch.zeros(num_probes, policy.history_length, observation.dim, device=device)
        self.failure_frame = torch.zeros(num_probes, dtype=torch.long, device=device)
        """Frame of each probe's first failure, -1 if none."""
        self.stop_frame = torch.zeros(num_probes, dtype=torch.long, device=device)
        self.frame_cap = torch.zeros(num_probes, dtype=torch.long, device=device)
        self._graphed_step = GraphedStep(self.environment.simulator, self._step, "evaluation probe", log)
        log(f"evaluation probe: {num_probes} worlds (tiles of {cfg.tile} frames)")

    def is_due(self, iteration: int) -> bool:
        return self.cfg.share > 0 and iteration >= self.cfg.start and iteration % self.cfg.every == 0

    @torch.no_grad()
    def _step(self) -> dict[str, torch.Tensor]:
        environment = self.environment
        observation = environment.observe()
        history = torch.cat((self.observation_history[:, 1:], observation.unsqueeze(1)), 1)
        goal = self.tracking.policy_goal(environment.frame, environment.simulator.read_state())
        scan = environment.policy_scan() if self.policy.decoder_scan else None
        action = self.policy(history, goal, scan)
        alive = ~environment.evaluation_done.clone()
        frame = environment.frame.clone()
        transition = environment.step(action)
        # A non-finite action counts as a failure
        failed = alive & (transition.terminated | ~torch.isfinite(action).all(-1))
        self.failure_frame.copy_(torch.where(failed, frame, self.failure_frame))
        environment.evaluation_done |= environment.frame >= self.stop_frame
        # Finished probes keep stepping with their frame capped, so that frame + 1 stays in the clip
        environment.frame.copy_(torch.minimum(environment.frame, self.frame_cap))
        self.observation_history.copy_(history)
        return {}

    @torch.no_grad()
    def sweep(self, iteration: int):
        """Run one sweep and update the focus of the reset curriculum."""
        cfg, motion, environment = self.cfg, self.motion, self.environment
        start = time.time()
        clip = motion.clip_of_frame[self.tile_start]
        lead = int(torch.randint(cfg.lead_range[0], cfg.lead_range[1] + 1, (1,)))
        first_frame = torch.maximum(self.tile_start - lead, motion.clip_start[clip])
        # A probe is done at its tile end or at the clip's last frame
        self.stop_frame.copy_(torch.minimum(self.tile_start + cfg.tile, motion.clip_end[clip]))
        self.frame_cap.copy_(torch.minimum(self.stop_frame, motion.clip_end[clip] - 1))
        self.failure_frame.fill_(-1)
        environment.evaluation_done.fill_(False)
        environment.evaluation_failed.fill_(False)
        environment.reset(torch.ones(environment.num_envs, dtype=torch.bool, device=first_frame.device), first_frame)
        # The first history holds copies of the first observation; the first step shifts it in again (the state has not
        # moved yet), as an eager loop would
        self.observation_history.copy_(environment.observe().unsqueeze(1).expand_as(self.observation_history))
        for _ in range(lead + cfg.tile):
            self._graphed_step()
        self._update_focus(iteration, lead, start)

    def _update_focus(self, iteration: int, lead: int, start: float):
        cfg, motion = self.cfg, self.motion
        failure_frame = self.failure_frame
        self.failure_count.mul_(cfg.decay)
        failure_bins = motion.frame_bin[failure_frame[failure_frame >= 0]]
        self.failure_count.index_add_(0, failure_bins, torch.ones_like(failure_bins, dtype=self.failure_count.dtype))
        if self.failure_count.sum() > 0:
            # focus[b] = sum of the failure counts of bins b .. b + window of the same clip: the window before a failure
            spread, focus = self.failure_count.clone(), self.failure_count.clone()
            for _ in range(cfg.window):
                is_not_last = (self.next_bin != torch.arange(motion.num_bins, device=focus.device)).float()
                spread = spread[self.next_bin] * is_not_last
                focus += spread
            self.curriculum.set_focus(focus / focus.sum(), cfg.share)
        failures = sorted(
            {
                (
                    motion.clip_names[int(motion.clip_of_frame[frame])],
                    int(frame - motion.clip_start[motion.clip_of_frame[frame]]),
                )
                for frame in failure_frame[failure_frame >= 0].tolist()
            }
        )
        num_failures = int((failure_frame >= 0).sum())
        self.log(
            f"evaluation probe it {iteration}: lead {lead} | {num_failures}/{len(failure_frame)} failures "
            f"{failures[:8]} | {time.time() - start:.1f} s"
        )

    def state_dict(self) -> dict:
        return {"failure_count": self.failure_count}

    def load_state_dict(self, state: dict):
        self.failure_count.copy_(state["failure_count"])
