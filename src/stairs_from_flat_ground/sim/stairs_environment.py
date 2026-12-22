"""Velocity-command episodes on stair terrains, for the evaluation of a velocity policy (``eval.stairs_evaluator``).

Every world follows a velocity command on its sub-terrain (``sim.terrain``), whose level and type are set by ``place``.
Episodes start on the spawn platform of the world's sub-terrain, in an upright reference pose turned to a random
heading. A world stops counting on a fall (base too low above the terrain under it, or too tilted); the worlds do not
reset by themselves (``evaluation_done`` / ``evaluation_failed``).

Every reset / step is a fixed-size masked operation on static tensors (CUDA-graph capturable).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stairs_from_flat_ground.core.height_map import HeightMap
from stairs_from_flat_ground.core.sim_context import SimContextLayout
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.sim.environment import ResetNoiseCfg, add_reset_noise
from stairs_from_flat_ground.sim.randomization import DomainRandomizer
from stairs_from_flat_ground.sim.simulator import Simulator
from stairs_from_flat_ground.sim.terrain import (
    TERRAIN_TYPES,
    StairsTerrainCfg,
    TerrainCurriculum,
    spawn_on_platform,
    terrain_height_map,
)
from stairs_from_flat_ground.tasks.height_scan import HeightScan, HeightScanCfg
from stairs_from_flat_ground.tasks.observation import ProprioceptiveObservation
from stairs_from_flat_ground.tasks.velocity import VelocityTask, VelocityTaskCfg

DEFAULT_HEIGHT_SCAN = HeightScanCfg()


@dataclass
class StairsTransition:
    """One control step of every world (tensors with num_envs rows)."""

    state: State
    next_state: State
    """Base positions relative to the world's spawn point (``Simulator.read_state``)."""
    next_base_pos_world: torch.Tensor
    """(num_envs, 3) world position of the base after the step (height-map queries)."""
    action: torch.Tensor
    previous_action: torch.Tensor
    command: torch.Tensor
    """The command the policy saw (num_envs, 3)."""
    terminated: torch.Tensor
    """The robot fell."""
    done: torch.Tensor
    """The episode ended (fell or timed out)."""
    episode_step: torch.Tensor
    foot_stumble: torch.Tensor
    """(num_envs,) stumble force summed over the feet, in robot weights (``Simulator.foot_stumble``; 0 without it)."""


class StairsEnvironment:
    def __init__(
        self,
        robot: RobotCfg,
        num_envs: int,
        terrain: StairsTerrainCfg,
        velocity: VelocityTask,
        observation: ProprioceptiveObservation,
        layout: SimContextLayout,
        device: str,
        height_scan: HeightScanCfg = DEFAULT_HEIGHT_SCAN,
        randomize: bool = False,
        reset_noise: ResetNoiseCfg | None = None,
        spawn_radius: float = 0.5,
        stumble_ratio: float | None = None,
    ):
        """``velocity``: commands (random only: its reference probability should be 0); ``randomize``, ``reset_noise``:
        the run's domain randomization and reset noise (default: nominal model, exact reset poses); ``spawn_radius``:
        half-side of the square around the spawn point where episodes start [m]; ``stumble_ratio``: measure the foot
        stumbles (``Simulator``), None: off."""
        self.robot = robot
        self.num_envs = num_envs
        self.device = device
        self.terrain_cfg = terrain
        self.velocity = velocity
        self.motion = velocity.motion
        self.observation = observation
        self.layout = layout
        self.randomize = randomize
        self.reset_noise = reset_noise
        self.spawn_radius = spawn_radius

        self.simulator = Simulator(robot, num_envs, device, terrain=terrain.entity_cfg(), stumble_ratio=stumble_ratio)
        self.height_map: HeightMap = terrain_height_map(self.simulator.sim.mj_model, terrain.height_resolution).to(
            device
        )
        entity = self.simulator.scene.terrain
        # mjlab's initial types are grid columns: the stair types only without variants
        assert terrain.num_variants == 1, "StairsEnvironment: no staircase variants (tread depths, styles: one only)"
        self.curriculum = TerrainCurriculum(
            terrain,
            entity.terrain_origins,
            entity.terrain_levels,
            entity.terrain_types,
            self.simulator.scene.env_origins,
        )
        self.height_scan = HeightScan(height_scan, device)
        self.xi = torch.zeros(num_envs, layout.dim, device=device)
        self.randomizer = DomainRandomizer(robot.domain_randomization, robot, self.simulator, layout, randomize)
        self.simulator.expand_model_fields(self.randomizer.model_fields)
        self.randomizer.startup(self.xi)
        self.action_scale = torch.tensor(robot.action_scale_list, device=device)

        # Episode tensors (static: always updated in place)
        self.episode_step = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.previous_action = torch.zeros(num_envs, robot.num_joints, device=device)
        self.previous_joint_target = torch.zeros(num_envs, robot.num_joints, device=device)
        self.command = torch.zeros(num_envs, 3, device=device)
        self.command_timer = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.spawn_xy = torch.zeros(num_envs, 2, device=device)
        """Start of the episode relative to the spawn point [m]."""
        self.frame = torch.zeros(num_envs, dtype=torch.long, device=device)
        """Reference frame of the reset pose (the command source needs a frame; commands are random)."""
        self.evaluation_done = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.evaluation_failed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.reset(torch.ones(num_envs, dtype=torch.bool, device=device))

    # ------------------------------------------------------------------ terrain queries
    def base_pos_world(self, state: State) -> torch.Tensor:
        return state.base_pos + self.simulator.scene.env_origins

    def base_height_above_terrain(self, base_pos_world: torch.Tensor) -> torch.Tensor:
        return base_pos_world[..., 2] - self.height_map.height(base_pos_world[..., :2])

    def walked_distance(self, state: State) -> torch.Tensor:
        """Horizontal distance from the start of the episode [m]."""
        return (state.base_pos[:, :2] - self.spawn_xy).norm(dim=-1)

    def place(self, level: torch.Tensor, terrain_type: torch.Tensor):
        """Evaluation: put every world on these levels and types (num_envs,), then reset all."""
        curriculum = self.curriculum
        curriculum.level.copy_(level)
        curriculum.terrain_type.copy_(terrain_type)
        curriculum.variant.zero_()
        curriculum.env_origins.copy_(curriculum.origin(level))
        self.reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    # ------------------------------------------------------------------ reset
    def reset(self, mask: torch.Tensor):
        """Reset the worlds where ``mask`` (num_envs,): an upright reference pose on the spawn platform, turned to a
        random heading, plus the reset noise. The other worlds are left bitwise unchanged."""
        num_envs, device = self.num_envs, self.device
        frames = self.velocity.sample_reset_frames(num_envs)
        state = self.velocity.reset_state(frames)
        # On an arm (narrow staircase, slope down, bridge): facing it
        terrain, terrain_type = self.terrain_cfg, self.curriculum.terrain_type
        on_arm = on_bridge = None
        if terrain.narrow_variants()[0] or any(terrain.arm_types()):
            on_arm = torch.tensor(terrain.arm_types(), device=device)[terrain_type]
            if terrain.narrow_variants()[0]:
                on_arm = on_arm | ((terrain_type > 0) & (terrain_type < len(TERRAIN_TYPES)))
        if "bridge" in terrain.obstacles:
            on_bridge = terrain_type == terrain.type_names.index("bridge")
        state, _ = spawn_on_platform(state, self.spawn_radius, on_arm, on_bridge)
        if self.reset_noise is not None:
            state = add_reset_noise(state, self.reset_noise)
        state.joint_pos = torch.clamp(
            state.joint_pos, self.velocity.kinematics.joint_pos_lower, self.velocity.kinematics.joint_pos_upper
        )
        self.simulator.reset_worlds(mask, state)

        mask_column = mask.unsqueeze(-1)
        self.previous_joint_target.copy_(torch.where(mask_column, state.joint_pos, self.previous_joint_target))
        self.previous_action.masked_fill_(mask_column, 0.0)
        self.episode_step.masked_fill_(mask, 0)
        self.spawn_xy.copy_(torch.where(mask_column, state.base_pos[:, :2], self.spawn_xy))
        self.frame.copy_(torch.where(mask, frames, self.frame))
        self.randomizer.reset(self.xi, mask)
        command, _ = self.velocity.draw_command_source(frames)
        self.command.copy_(torch.where(mask_column, command, self.command))
        self.command_timer.copy_(torch.where(mask, self.velocity.cfg.resample_steps, self.command_timer))

    # ------------------------------------------------------------------ observation
    def observe(self) -> torch.Tensor:
        """(num_envs, observation dim) the policy's observation (noisy when randomized)."""
        observation = self.velocity.compute_observation(self.simulator.read_state(), self.previous_action, self.xi)
        return self.observation.add_noise(observation) if self.randomize else observation

    def scan(self) -> torch.Tensor:
        """(num_envs, height scan dim) exact height scan of the current state."""
        state = self.simulator.read_state()
        return self.height_scan(self.height_map, self.base_pos_world(state), state.base_rot)

    # ------------------------------------------------------------------ step
    def step(self, action: torch.Tensor) -> StairsTransition:
        """Apply ``action`` (num_envs, num_joints) for one control step. The finished worlds are not reset."""
        state = self.simulator.read_state()
        xi = self.xi
        previous_action, episode_step, command = (
            self.previous_action.clone(),
            self.episode_step.clone(),
            self.command.clone(),
        )
        joint_target = (
            self.simulator.default_joint_pos + self.layout.get(xi, "joint_offset") + self.action_scale * action
        )
        self.simulator.step(joint_target, self.previous_joint_target, self.randomizer.delay(xi))
        next_state = self.simulator.read_state()
        next_base_pos_world = self.base_pos_world(next_state)

        # The standard fall condition whatever the run's (VelocityCfg.fall_height, fall_tilt): comparable evaluations
        fell = (self.base_height_above_terrain(next_base_pos_world) < self.robot.fall_height) | (
            1 - next_state.base_rot[:, 2, 2] > VelocityTaskCfg.fall_tilt
        )
        done = fell
        if self.randomizer.push_enabled:
            self.randomizer.push(done)

        self._advance_commands()
        self.previous_joint_target.copy_(joint_target)
        self.previous_action.copy_(action)
        self.episode_step.copy_(episode_step + 1)
        self.evaluation_failed |= fell & ~self.evaluation_done
        self.evaluation_done |= done
        return StairsTransition(
            state=state,
            next_state=next_state,
            next_base_pos_world=next_base_pos_world,
            action=action.clone(),
            previous_action=previous_action,
            command=command,
            terminated=fell,
            done=done,
            episode_step=episode_step,
            foot_stumble=(
                self.simulator.foot_stumble.sum(-1)
                if self.simulator.foot_stumble is not None
                else torch.zeros(self.num_envs, device=self.device)
            ),
        )

    def _advance_commands(self) -> torch.Tensor:
        """A new random command every resample_steps steps (in place). Returns the redrawn worlds (num_envs,)."""
        timer = self.command_timer - 1
        redraw = timer <= 0
        new_command, _ = self.velocity.draw_command_source(self.frame)
        self.command.copy_(torch.where(redraw.unsqueeze(-1), new_command, self.command))
        self.command_timer.copy_(torch.where(redraw, self.velocity.cfg.resample_steps, timer))
        return redraw
