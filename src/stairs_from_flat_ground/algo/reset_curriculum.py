"""Where tracking episodes start: return-based sampling over the 1 s reset bins (SuperMimic paper Appendix D.1).

Bins whose episodes earn a low return are sampled more often (``ResetCurriculumCfg``). On top of it (InstantTrack): a
share ``failure_share`` of the resets goes one bin before the bins where episodes recently failed, and the evaluation
probe (``set_focus``) can send a share of the resets to a distribution of its own.

Every update is a fixed-size device operation (no host sync), so it runs inside the captured collection step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stairs_from_flat_ground.motion.library import BIN_FRAMES, MotionLibrary
from stairs_from_flat_ground.tasks.tracking import MAX_STEP_REWARD


def _bin_average_update(
    statistic: torch.Tensor, bins: torch.Tensor, values: torch.Tensor, weights: torch.Tensor, keep: float
) -> torch.Tensor:
    """Exponential moving average of a per-bin statistic: the samples of each bin (with weight 1; weight-0 samples are
    ignored) are averaged, then each bin with at least one sample takes one step: keep x old + (1 - keep) x mean."""
    sums = torch.zeros_like(statistic).index_add_(0, bins, values * weights)
    counts = torch.zeros_like(statistic).index_add_(0, bins, weights)
    return torch.where(counts > 0, keep * statistic + (1 - keep) * sums / counts.clamp(min=1), statistic)


@dataclass(frozen=True)
class ResetCurriculumCfg:
    """Reset distribution over the bins: uniform_share + return_share + keep_share = 1, then failure_share of it moved
    before the recent failures."""

    uniform_share: float = 0.5
    """Share spread uniformly over the bins."""
    return_share: float = 0.4
    """Share following softmax(-steepness x bin return / max return): the bins with a low return first."""
    keep_share: float = 0.1
    """Share following a slow average of the return-based distribution: recently mastered bins keep some practice."""
    steepness: float = 25.0
    """Gain of the return-based softmax."""
    keep_average_rate: float = 0.001
    """Step of the slow average, per collection step in which an episode ended."""
    return_keep: float = 0.8
    """Moving-average factor of a bin's return, per collection step with episodes started in that bin."""
    failure_share: float = 0.3
    """Share of the resets one bin before the bins where episodes recently failed (0: off)."""
    failure_keep: float = 0.9
    """Moving-average factor of a bin's termination rate, per collection step with episodes ending in that bin."""
    failure_fade: float = 0.999
    """Decay of every bin's termination rate per collection step in which an episode ended (bins no episode ends in
    any more fade out)."""

    def __post_init__(self):
        total = self.uniform_share + self.return_share + self.keep_share
        assert abs(total - 1) < 1e-6, f"uniform + return + keep shares must sum to 1, not {total}"


class ResetCurriculum:
    def __init__(self, motion: MotionLibrary, gamma: float, cfg: ResetCurriculumCfg, device: str):
        self.motion = motion
        self.gamma = gamma
        self.cfg = cfg
        self.max_return = MAX_STEP_REWARD / (1 - gamma)
        """Discounted return of an episode at the maximum reward forever."""
        num_bins = motion.num_bins
        self.bin_return = torch.zeros(num_bins, device=device)
        """(num_bins,) moving average of the discounted return of the episodes started in each bin."""
        self.bin_weight_average = torch.full((num_bins,), 1.0 / num_bins, device=device)
        """(num_bins,) slow moving average of the return-based distribution (keeps sampling bins mastered recently)."""
        self.bin_failure = torch.zeros(num_bins, device=device)
        """(num_bins,) moving average of the termination rate of the episodes that ended in each bin."""
        previous = torch.arange(num_bins, device=device) - 1
        same_clip = (previous >= 0) & (motion.bin_clip[previous.clamp(min=0)] == motion.bin_clip)
        self.previous_bin = torch.where(same_clip, previous, previous + 1)
        """(num_bins,) the bin before each bin in its clip (itself for a clip's first bin)."""
        # Distribution and share of the evaluation probe (eprobe), static tensors updated in place by set_focus
        self.focus_distribution = torch.full((num_bins,), 1.0 / num_bins, device=device)
        self.focus_share = torch.zeros((), device=device)

    def set_focus(self, distribution: torch.Tensor, share: float):
        self.focus_distribution.copy_(distribution)
        self.focus_share.fill_(share)

    def bin_probabilities(self, advance: torch.Tensor) -> torch.Tensor:
        """(num_bins,) reset distribution. ``advance`` (0-dim bool): whether the slow average takes a step (only when an
        episode ended)."""
        cfg, num_bins = self.cfg, self.motion.num_bins
        return_based = torch.softmax(-cfg.steepness * self.bin_return / self.max_return, 0)
        rate = cfg.keep_average_rate
        self.bin_weight_average.copy_(
            torch.where(advance, self.bin_weight_average * (1 - rate) + rate * return_based, self.bin_weight_average)
        )
        probabilities = (
            cfg.uniform_share / num_bins
            + cfg.return_share * return_based
            + cfg.keep_share * self.bin_weight_average / self.bin_weight_average.sum()
        )
        if cfg.failure_share > 0:
            # Failures moved one bin earlier: the episode starts before the hard part
            failure = torch.zeros_like(self.bin_failure).index_add_(0, self.previous_bin, self.bin_failure)
            failure = failure / failure.sum().clamp(min=1e-6)
            share = cfg.failure_share
            probabilities = (1 - share) * probabilities + share * torch.where(failure.sum() > 0, failure, probabilities)
        # A focus share of 0 leaves the probabilities bitwise unchanged
        return (1 - self.focus_share) * probabilities + self.focus_share * self.focus_distribution

    def sample_frames(self, num: int, advance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(num,) start frames and their bins: a bin from ``bin_probabilities``, then a uniform frame in it (at least
        one step before the clip end)."""
        motion = self.motion
        bins = torch.multinomial(self.bin_probabilities(advance), num, replacement=True)
        start = motion.bin_start[bins]
        end = torch.minimum(start + BIN_FRAMES, motion.clip_end[motion.bin_clip[bins]])
        frames = start + (torch.rand(num, device=start.device) * (end - start).float()).long()
        return frames, bins

    def update(
        self,
        ended: torch.Tensor,
        start_bin: torch.Tensor,
        last_frame: torch.Tensor,
        terminated: torch.Tensor,
        discounted_return: torch.Tensor,
        undiscounted_return: torch.Tensor,
        length: torch.Tensor,
    ):
        """Update the bin statistics with the episodes that ``ended`` (num_envs,) bool. Truncated episodes bootstrap
        their return with their mean reward continued forever."""
        cfg = self.cfg
        weight = ended.float()
        length = length.float()
        bootstrap = torch.where(
            terminated, 0.0, (self.gamma**length) * (undiscounted_return / length) / (1 - self.gamma)
        )
        self.bin_return.copy_(
            _bin_average_update(self.bin_return, start_bin, discounted_return + bootstrap, weight, cfg.return_keep)
        )
        if cfg.failure_share > 0:
            motion = self.motion
            end_bin = motion.frame_bin[last_frame.clamp(max=motion.num_frames - 1)]
            # Bins no episode ends in any more fade out
            faded = torch.where(ended.any(), self.bin_failure * cfg.failure_fade, self.bin_failure)
            self.bin_failure.copy_(_bin_average_update(faded, end_bin, terminated.float(), weight, cfg.failure_keep))

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "bin_return": self.bin_return,
            "bin_weight_average": self.bin_weight_average,
            "bin_failure": self.bin_failure,
            "focus_distribution": self.focus_distribution,
            "focus_share": self.focus_share,
        }

    def load_state_dict(self, state: dict[str, torch.Tensor]):
        for name, value in state.items():
            getattr(self, name).copy_(value)
