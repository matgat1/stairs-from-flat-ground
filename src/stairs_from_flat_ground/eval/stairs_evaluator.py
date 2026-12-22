"""Evaluation on the stair terrains: every (terrain type, level) cell gets ``repeats`` worlds, each walking with a fixed
command from its spawn platform for ``steps`` control steps, nominal model (no randomization, exact reset poses with a
random heading). Success: the robot walked past the staircase (``success_distance`` from its start) without falling;
a world stops counting once it got there (it would walk on into the neighbouring sub-terrains).

Foot strikes: a foot running into a riser (its horizontal contact force with the terrain above ``stumble_ratio`` x its
vertical one, which friction alone cannot give: ``Simulator.foot_stumble``) by more than ``strike_force`` robot weights.
A strike is counted once when it starts (the step where the summed stumble force of the feet goes above the
threshold), while the world counts.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Protocol

import torch

from stairs_from_flat_ground.components import Components
from stairs_from_flat_ground.sim.stairs_environment import DEFAULT_HEIGHT_SCAN, StairsEnvironment
from stairs_from_flat_ground.sim.terrain import TERRAIN_TYPES, StairsTerrainCfg
from stairs_from_flat_ground.tasks.height_scan import HeightScanCfg
from stairs_from_flat_ground.tasks.velocity import VelocityTask


class Controller(Protocol):
    def reset(self, environment: StairsEnvironment): ...

    def act(self, environment: StairsEnvironment) -> torch.Tensor:
        """(num_envs, num_joints) action of the current state."""
        ...


@dataclass
class StairsResult:
    success_rate: torch.Tensor
    """(num_types, num_levels)."""
    fall_rate: torch.Tensor
    walked_distance: torch.Tensor
    """(num_types, num_levels) mean distance from the start at the end, at the fall or on success [m]."""
    step_heights: list[float]
    strikes: torch.Tensor
    """(num_types, num_levels) mean number of foot strikes per world (see the module docstring)."""

    def table(self) -> str:
        lines = ["level  step[cm]  " + "  ".join(f"{name:>30}" for name in TERRAIN_TYPES)]
        lines.append(" " * 17 + "  ".join(f"{'success  fall  dist[m]  strikes':>30}" for _ in TERRAIN_TYPES))
        for level, height in enumerate(self.step_heights):
            cells = [
                f"{self.success_rate[t, level]:>12.2f}{self.fall_rate[t, level]:>6.2f}"
                f"{self.walked_distance[t, level]:>8.2f}{self.strikes[t, level]:>9.2f}"
                for t in range(len(TERRAIN_TYPES))
            ]
            lines.append(f"{level:>5}  {100 * height:>8.1f}  " + "  ".join(f"{cell:>30}" for cell in cells))
        return "\n".join(lines)

    def summary(self) -> dict[str, float]:
        """Mean success per terrain type."""
        return {f"success_{name}": self.success_rate[t].mean().item() for t, name in enumerate(TERRAIN_TYPES)}


class StairsEvaluator:
    def __init__(
        self,
        components: Components,
        terrain: StairsTerrainCfg,
        repeats: int = 16,
        command: tuple[float, float, float] = (0.5, 0.0, 0.0),
        steps: int = 500,
        success_distance: float = 3.5,
        height_scan: HeightScanCfg = DEFAULT_HEIGHT_SCAN,
        stumble_ratio: float = 2.0,
        strike_force: float = 0.05,
        reset_on_ground: bool = True,
    ):
        """``success_distance``: the stairs end 3 m from the sub-terrain center with the default terrain.
        ``stumble_ratio``, ``strike_force``: foot strikes (module docstring). ``reset_on_ground``: start poses on the
        ground whatever the run's setting (``VelocityTaskCfg.reset_on_ground``)."""
        self.strike_force = strike_force
        device = components.cfg.device
        self.components = components
        self.terrain = terrain
        self.repeats = repeats
        self.steps = steps
        self.success_distance = success_distance
        num_types, num_levels = len(TERRAIN_TYPES), terrain.num_levels
        self.num_envs = num_types * num_levels * repeats
        cell = torch.arange(self.num_envs, device=device) // repeats
        self.terrain_type, self.level = cell // num_levels, cell % num_levels
        self.velocity = VelocityTask(
            dataclasses.replace(components.velocity.cfg, reference_probability=0.0, reset_on_ground=reset_on_ground),
            components.robot,
            components.motion,
            components.kinematics,
            components.observation,
            device,
        )
        self.environment = StairsEnvironment(
            components.robot, self.num_envs, terrain, self.velocity, components.observation, components.layout,
            device, height_scan=height_scan, stumble_ratio=stumble_ratio,
        )  # fmt: skip
        self.command = torch.tensor(command, device=device)

    @torch.no_grad()
    def evaluate(self, controller: Controller) -> StairsResult:
        environment = self.environment
        environment.evaluation_done.fill_(False)
        environment.evaluation_failed.fill_(False)
        environment.place(self.level, self.terrain_type)
        environment.command.copy_(self.command.expand_as(environment.command))
        environment.command_timer.fill_(10**9)
        controller.reset(environment)
        device = self.command.device
        walked = torch.zeros(self.num_envs, device=device)
        reached = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        fell = torch.zeros_like(reached)
        strikes = torch.zeros(self.num_envs, device=device)
        striking = torch.zeros_like(reached)
        for _ in range(self.steps):
            action = controller.act(environment)
            counting = ~environment.evaluation_done & ~reached
            transition = environment.step(action)
            now_striking = transition.foot_stumble > self.strike_force
            strikes += (counting & now_striking & ~striking).float()
            striking = now_striking
            walked = torch.where(counting, environment.walked_distance(transition.next_state), walked)
            fell |= counting & transition.terminated
            reached |= counting & ~transition.terminated & (walked > self.success_distance)
        shape = (len(TERRAIN_TYPES), self.terrain.num_levels, self.repeats)
        return StairsResult(
            success_rate=reached.float().view(shape).mean(-1).cpu(),
            fall_rate=fell.float().view(shape).mean(-1).cpu(),
            walked_distance=walked.view(shape).mean(-1).cpu(),
            step_heights=[self.terrain.step_height(level) for level in range(self.terrain.num_levels)],
            strikes=strikes.view(shape).mean(-1).cpu(),
        )


class PolicyController:
    """The run's velocity policy (velocity encoder + decoder). A policy trained on terrains (``--use-terrain``) reads
    the exact height scan (the environment's scan must be the run's)."""

    def __init__(self, components: Components):
        self.policy = components.policy
        self.history: torch.Tensor | None = None

    def reset(self, environment: StairsEnvironment):
        self.history = None

    def act(self, environment: StairsEnvironment) -> torch.Tensor:
        observation = environment.observe()
        if self.history is None:
            self.history = observation.unsqueeze(1).repeat(1, self.policy.history_length, 1)
        else:
            self.history = torch.cat((self.history[:, 1:], observation.unsqueeze(1)), 1)
        scan = environment.scan() if self.policy.scan_dim > 0 else None
        action, _ = self.policy.forward_velocity(self.history, environment.command, scan=scan)
        return action
