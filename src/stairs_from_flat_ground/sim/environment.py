"""Episodes on top of the simulator: tracking worlds and velocity worlds, resets, rewards, terminations.

Worlds [0, num_tracking_envs) track the reference motion (``TrackingTask``); worlds [num_tracking_envs, num_envs)
follow velocity commands (``VelocityTask``): their own reward, fall-only termination, episodes not cut at the clip end
and no part in the reset curriculum. Both kinds reset to reference states.

With a terrain (``TerrainCfg``, ``--use-terrain``), the velocity worlds walk on the stair grid: each episode starts on
the spawn platform of its sub-terrain in an upright reference pose turned to a random heading, falls are measured
from the terrain under the base, and at each episode end the world moves one level up if it crossed its staircase,
down if it fell before (or refused it, ``demote_refusals``; ``sim/terrain.py``). The tracking worlds stand on the flat
border beside the grid.

Every episode tensor is a static tensor updated in place, and every reset / step is a fixed-size masked operation: a
whole collection step (observe, act, step, end the finished episodes) can be captured in a CUDA graph as is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from stairs_from_flat_ground.algo.reset_curriculum import ResetCurriculum
from stairs_from_flat_ground.core.rotations import heading_angle, matmul3, so3_exp, wrap_angle
from stairs_from_flat_ground.core.sim_context import SimContextLayout
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.sim.randomization import DomainRandomizer
from stairs_from_flat_ground.sim.simulator import ExtraBox, Simulator
from stairs_from_flat_ground.sim.terrain import (
    TERRAIN_TYPES,
    CrossingProgress,
    TerrainCfg,
    TerrainCurriculum,
    spawn_on_platform,
    terrain_height_map,
    types_by_share,
)
from stairs_from_flat_ground.tasks.observation import ProprioceptiveObservation
from stairs_from_flat_ground.tasks.terrain_sensing import TerrainSensing
from stairs_from_flat_ground.tasks.tracking import MAX_STEP_REWARD, TrackingTask
from stairs_from_flat_ground.tasks.velocity import VelocityTask


@dataclass(frozen=True)
class ResetNoiseCfg:
    """Half-ranges of the uniform offsets from the reference state at episode start (BeyondMimic's G1 values)."""

    base_pos: tuple[float, float, float] = (0.05, 0.05, 0.01)
    base_rot: tuple[float, float, float] = (0.1, 0.1, 0.2)
    """Rotation vector [rad], applied in the world frame."""
    base_lin_vel: tuple[float, float, float] = (0.5, 0.5, 0.2)
    base_ang_vel: tuple[float, float, float] = (0.52, 0.52, 0.78)
    joint_pos: float = 0.1
    joint_vel: float = 0.0


def add_reset_noise(state: State, noise: ResetNoiseCfg) -> State:
    """``state`` plus uniform offsets of the given half-ranges (base rotation: a world-frame rotation vector)."""
    num_envs, device = state.base_pos.shape[0], state.base_pos.device

    def uniform(half_ranges: tuple[float, ...]) -> torch.Tensor:
        return torch.stack([torch.empty(num_envs, device=device).uniform_(-h, h) for h in half_ranges], -1)

    base_pos = state.base_pos + uniform(noise.base_pos)
    base_rot = matmul3(so3_exp(uniform(noise.base_rot)), state.base_rot)
    base_lin_vel = state.base_lin_vel + uniform(noise.base_lin_vel)
    base_ang_vel = state.base_ang_vel + uniform(noise.base_ang_vel)
    joint_pos = state.joint_pos + torch.empty_like(state.joint_pos).uniform_(-noise.joint_pos, noise.joint_pos)
    joint_vel = state.joint_vel
    if noise.joint_vel > 0:
        joint_vel = joint_vel + torch.empty_like(joint_vel).uniform_(-noise.joint_vel, noise.joint_vel)
    return State(base_pos, base_rot, base_lin_vel, base_ang_vel, joint_pos, joint_vel)


@dataclass
class Transition:
    """One control step of every world (tensors with num_envs rows)."""

    state: State
    action: torch.Tensor
    previous_action: torch.Tensor
    frame: torch.Tensor
    """Reference frame of ``state``."""
    next_state: State
    reward: torch.Tensor
    terminated: torch.Tensor
    """The episode ended by a termination (fell, too far from the reference)."""
    done: torch.Tensor
    """The episode ended (terminated or timed out)."""
    episode_step: torch.Tensor
    xi: torch.Tensor
    cut: torch.Tensor
    """The world model must not chain this transition with the next one (episode end or push)."""
    command: torch.Tensor | None = None
    """Velocity worlds: the command the policy saw (num_envs, 3)."""
    command_from_reference: torch.Tensor | None = None
    terrain_origin: torch.Tensor | None = None
    """With a terrain: (num_envs, 3) world position the states are relative to (the world's spawn point)."""


class MimicEnvironment:
    def __init__(
        self,
        robot: RobotCfg,
        num_envs: int,
        tracking: TrackingTask,
        observation: ProprioceptiveObservation,
        layout: SimContextLayout,
        device: str,
        curriculum: ResetCurriculum | None = None,
        velocity: VelocityTask | None = None,
        num_velocity_envs: int = 0,
        randomize: bool = True,
        reset_noise: ResetNoiseCfg | None = ResetNoiseCfg(),
        max_episode_steps: int = 500,
        gamma: float = 0.99,
        terrain: TerrainCfg | None = None,
        stumble_ratio: float | None = None,
    ):
        """``curriculum``: where tracking episodes start (None: evaluation, the frames are given to ``reset``).
        ``randomize``: domain randomization, observation noise and pushes. ``reset_noise``: None for exact starts.
        Without a curriculum (evaluation), episodes do not reset by themselves: ``evaluation_done`` / ``_failed`` record
        how they ended. ``terrain``: stair terrains under the velocity worlds, and the scenes of the clips on terrain
        under the tracking worlds playing them (required by such clips). ``stumble_ratio``: measure the foot stumbles
        (``Simulator.foot_stumble``, evaluation of the foot strikes); None: off."""
        self.robot = robot
        self.num_envs = num_envs
        self.device = device
        self.tracking = tracking
        self.motion = tracking.motion
        self.observation = observation
        self.layout = layout
        self.curriculum = curriculum
        self.velocity = velocity if num_velocity_envs > 0 else None
        self.num_tracking_envs = num_envs - (num_velocity_envs if self.velocity is not None else 0)
        self.randomize = randomize
        self.reset_noise = reset_noise
        # Evaluation (no curriculum): episodes are not cut by length
        self.max_episode_steps = max_episode_steps if curriculum is not None else 10**9
        self.gamma = gamma

        self.terrain_cfg = terrain
        assert terrain is not None or not any(self.motion.clip_terrain), "clips on terrain: use_terrain"
        self.simulator = Simulator(
            robot,
            num_envs,
            device,
            # Only the velocity worlds walk on the stair grid: without them (evaluation, probe), a flat one is faster
            terrain=terrain.stairs.entity_cfg(flat=self.velocity is None) if terrain else None,
            extra_terrain_boxes=self._clip_scene_boxes(terrain) if terrain else (),
            stumble_ratio=stumble_ratio,
        )
        self.xi = torch.zeros(num_envs, layout.dim, device=device)
        """(num_envs, layout.dim) sim context of each world."""
        self.randomizer = DomainRandomizer(robot.domain_randomization, robot, self.simulator, layout, randomize)
        self.simulator.expand_model_fields(self.randomizer.model_fields)
        self.randomizer.startup(self.xi)
        self.action_scale = torch.tensor(robot.action_scale_list, device=device)

        # Episode tensors (static: always updated in place)
        self.frame = torch.zeros(num_envs, dtype=torch.long, device=device)
        """Reference frame of the current state (velocity worlds: pointer of the reference command)."""
        self.episode_step = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.previous_action = torch.zeros(num_envs, robot.num_joints, device=device)
        self.previous_joint_target = torch.zeros(num_envs, robot.num_joints, device=device)
        """Joint targets of the previous control step (tracked during the command delay)."""
        self.start_bin = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.discounted_return = torch.zeros(num_envs, device=device)
        self.undiscounted_return = torch.zeros(num_envs, device=device)
        self.evaluation_done = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.evaluation_failed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.is_velocity_world = torch.arange(num_envs, device=device) >= self.num_tracking_envs
        if self.velocity is not None:
            self.command = torch.zeros(num_envs, 3, device=device)
            """(num_envs, 3) current command (vx, vy, wz); tracking worlds carry values nothing reads."""
            self.command_from_reference = torch.zeros(num_envs, dtype=torch.bool, device=device)
            self.command_timer = torch.zeros(num_envs, dtype=torch.long, device=device)
            """Control steps until a new command source is drawn."""
        self.terrain_sensing: TerrainSensing | None = None
        self.terrain_curriculum: TerrainCurriculum | None = None
        self.stairs_command_range: tuple[torch.Tensor, torch.Tensor] | None = None
        """(low (3,), high (3,)) of the random commands of the stair worlds (TerrainCfg.stairs_command_range)."""
        if terrain is not None:
            self._set_up_terrain(terrain)
        if curriculum is not None:
            self.reset(torch.ones(num_envs, dtype=torch.bool, device=device))

    def _clip_scene_boxes(self, terrain: TerrainCfg) -> tuple[ExtraBox, ...]:
        """The boxes of the clips on terrain, each clip's scene moved to its origin (TerrainCfg.clip_scene_origins)."""
        on_terrain = [clip for clip, boxes in enumerate(self.motion.clip_terrain) if boxes is not None]
        origins = terrain.clip_scene_origins(len(on_terrain))
        self.clip_scene_origin = dict(zip(on_terrain, origins.tolist(), strict=True))
        """{clip on terrain: world origin of its scene}."""
        boxes = []
        for clip, origin in self.clip_scene_origin.items():
            for box in self.motion.clip_terrain[clip]:
                center = tuple(c + o for c, o in zip(box.center, origin, strict=True))
                boxes.append(ExtraBox(center, box.half_size, box.quat_wxyz))
        return tuple(boxes)

    def _set_up_terrain(self, terrain: TerrainCfg):
        """Height map, scans, level curriculum of the velocity worlds and their episode bookkeeping, origin of each
        clip (its scene for a clip on terrain, else the flat tracking point)."""
        num_envs, device, motion = self.num_envs, self.device, self.motion
        tracking_origin = torch.tensor(terrain.tracking_origin(), device=device)
        # The tracking worlds walk where their clips go: the flat border must hold them, and a clip on terrain must
        # stay in its own scene's cell
        flat = ~motion.frame_on_terrain
        clip_reach = float(motion.base_pos[flat, :2].abs().max()) if flat.any() else 0.0
        assert clip_reach < terrain.stairs.outer_border / 2 - 1.0, (
            f"the clips reach {clip_reach:.1f} m from their origin: raise terrain.stairs.outer_border"
        )
        if motion.frame_on_terrain.any():
            scene_reach = float(motion.base_pos[motion.frame_on_terrain, :2].abs().max())
            for clip in self.clip_scene_origin:
                for box in motion.clip_terrain[clip]:
                    cos, sin = math.cos(box.yaw), math.sin(box.yaw)
                    for sign_x, sign_y in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                        local_x, local_y = sign_x * box.half_size[0], sign_y * box.half_size[1]
                        corner_x = box.center[0] + cos * local_x - sin * local_y
                        corner_y = box.center[1] + sin * local_x + cos * local_y
                        scene_reach = max(scene_reach, abs(corner_x), abs(corner_y))
            assert scene_reach < terrain.clip_spacing / 2 - 0.1, (
                f"a clip scene reaches {scene_reach:.2f} m from its origin: raise terrain.clip_spacing"
            )
        self.clip_origin = tracking_origin.repeat(motion.num_clips, 1)
        """(num_clips, 3) world origin of each clip's episodes (tracking worlds)."""
        for clip, origin in self.clip_scene_origin.items():
            self.clip_origin[clip] = torch.tensor(origin, device=device)
        height_map = terrain_height_map(self.simulator.sim.mj_model, terrain.stairs.height_resolution).to(device)
        self.terrain_sensing = TerrainSensing(height_map, terrain.height_scan, terrain.scan_noise, device)
        if self.velocity is not None:
            self.velocity.set_height_map(height_map)  # riser clearance
        num_velocity_envs = num_envs - self.num_tracking_envs
        # The last velocity worlds play the clips on terrain on their scenes (TerrainCfg.scene_share)
        num_scene_envs = round(terrain.scene_share * num_velocity_envs) if self.velocity is not None else 0
        assert num_scene_envs == 0 or len(self.velocity.scene_reset_frames) > 0, "scene_share: no clip on terrain"
        self.on_scene = torch.arange(num_envs, device=device) >= num_envs - num_scene_envs
        """Velocity worlds on the scenes of the clips on terrain (reference commands, out of the level curriculum)."""
        self.has_scene_worlds = num_scene_envs > 0
        num_grid_envs = num_velocity_envs - num_scene_envs
        level = torch.randint(0, terrain.stairs.initial_max_level + 1, (num_envs,), device=device)
        terrain_type = torch.zeros(num_envs, dtype=torch.long, device=device)
        grid = slice(self.num_tracking_envs, self.num_tracking_envs + num_grid_envs)
        terrain_type[grid] = types_by_share(num_grid_envs, terrain.stairs.all_type_shares(), device)
        entity = self.simulator.scene.terrain
        self.terrain_curriculum = TerrainCurriculum(
            terrain.stairs,
            entity.terrain_origins,
            level,
            terrain_type,
            self.simulator.scene.env_origins,
            managed=self.is_velocity_world & ~self.on_scene,
            unmanaged_origin=tracking_origin,
        )
        self.on_stairs = self.is_velocity_world & ~self.on_scene & (terrain_type != TERRAIN_TYPES.index("flat"))
        """Velocity worlds on a staircase or an obstacle (random commands only; their type never changes)."""
        self.on_staircase = self.on_stairs & (terrain_type < len(TERRAIN_TYPES))
        """Without the obstacles (the staircase variants only concern these)."""
        self.has_free_commands = terrain.free_command_share > 0 and self.velocity is not None
        if self.has_free_commands:
            assert terrain.stairs_command_range is not None, "free commands: stairs_command_range for the others"
            ranges = torch.tensor(terrain.free_command_range, device=device)
            self.free_command_range = (ranges[:, 0], ranges[:, 1])
            """(low (3,), high (3,)) of the free commands."""
            self.free_episode = torch.zeros(num_envs, dtype=torch.bool, device=device)
            """The episode has free commands (drawn when the previous one ends; none in the first episodes)."""
            self.free_started = torch.zeros(num_envs, dtype=torch.bool, device=device)
            """The commands of a free episode are free now (else it still walks onto the obstacle)."""
        if terrain.stairs_command_range is not None:
            ranges = terrain.stairs_command_range  # ((low, high) of vx, vy, wz)
            self.stairs_command_range = (
                torch.tensor([low for low, _ in ranges], device=device),
                torch.tensor([high for _, high in ranges], device=device),
            )
        self.narrow_variant = torch.tensor(terrain.stairs.narrow_variants(), device=device)
        """(num_variants,) whether each staircase variant is narrow (StairsTerrainCfg.stair_styles)."""
        arm_types = terrain.stairs.arm_types()
        self.arm_type = torch.tensor(arm_types, device=device)
        """(num_types,) whether each terrain type is an obstacle crossed along an arm (terrain.ARM_OBSTACLES)."""
        self.has_arms = self.velocity is not None and (bool(self.narrow_variant.any()) or any(arm_types))
        """Velocity worlds can be on an arm: narrow staircase, slope down, bridge (not in a tracking-only environment:
        evaluation, probe)."""
        self.on_bridge = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.has_bridges = "bridge" in terrain.stairs.obstacles
        if self.has_bridges:
            self.on_bridge = self.on_stairs & (terrain_type == terrain.stairs.type_names.index("bridge"))
        self.target_heading = torch.zeros(num_envs, device=device)
        """Heading the yaw-rate command of a world on an arm holds: the arm it starts facing [rad]."""
        self.scan_errors = self.terrain_sensing.draw_errors(num_envs)
        """Errors of the policy's scan, drawn per episode."""
        self.progress = CrossingProgress(num_envs, device)

    @property
    def terrain_origin(self) -> torch.Tensor:
        """(num_envs, 3) world position the states are relative to (with a terrain)."""
        return self.simulator.scene.env_origins

    # ------------------------------------------------------------------ reset
    def on_arms(self) -> torch.Tensor:
        """(num_envs,) the velocity worlds crossing along an arm: on a narrow staircase (their current variant) or on an
        obstacle of ``terrain.ARM_OBSTACLES``."""
        curriculum = self.terrain_curriculum
        on_narrow_stairs = self.on_staircase & self.narrow_variant[curriculum.variant]
        return on_narrow_stairs | (self.on_stairs & self.arm_type[curriculum.terrain_type])

    def _spawn_on_terrain(self, state: State) -> State:
        """``state`` (reference states) moved onto the spawn platform of each world (``spawn_on_platform``); the heading
        of the arm drawn for each world goes to ``spawn_axis``."""
        spawned, self.spawn_axis = spawn_on_platform(
            state,
            self.terrain_cfg.spawn_radius,
            self.on_arms() if self.has_arms else None,
            self.on_bridge if self.has_bridges and self.has_arms else None,
        )
        return spawned

    def _draw_command_source(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The velocity task's command sources; with a terrain, the worlds on a staircase take random commands only
        (the clips walk on flat ground)."""
        command, from_reference = self.velocity.draw_command_source(frames)
        if self.terrain_sensing is not None:
            if self.stairs_command_range is not None:  # every command of a stair world from its own range
                replace = self.on_stairs
                random_command = self.velocity.sample_random_commands(self.num_envs, *self.stairs_command_range)
            else:
                replace = from_reference & self.on_stairs
                random_command = self.velocity.sample_random_commands(self.num_envs)
            if self.has_free_commands:
                free_command = self.velocity.sample_random_commands(
                    self.num_envs, *self.free_command_range, self.terrain_cfg.free_stand_probability
                )
                random_command = torch.where(self.free_started.unsqueeze(-1), free_command, random_command)
            command = torch.where(replace.unsqueeze(-1), random_command, command)
            from_reference = from_reference & ~self.on_stairs
            # The scene worlds always follow their clip's reference command
            command = torch.where(self.on_scene.unsqueeze(-1), self.velocity.reference_command[frames], command)
            from_reference = torch.where(self.on_scene, ~self.velocity.at_clip_end(frames), from_reference)
        return command, from_reference

    def reset(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        """Reset the worlds where ``mask`` (num_envs,) is true to the reference state of ``frames`` (num_envs,), plus
        the reset noise. Default frames: tracking worlds from the curriculum, velocity worlds uniformly over the upright
        bins. The other worlds are left bitwise unchanged."""
        num_envs, motion = self.num_envs, self.motion
        if frames is None:
            # The curriculum's slow average only advances when a tracking episode ended
            frames, bins = self.curriculum.sample_frames(num_envs, advance=(mask & ~self.is_velocity_world).any())
            if self.velocity is not None:
                velocity_frames = self.velocity.sample_reset_frames(num_envs)
                if self.terrain_sensing is not None and self.has_scene_worlds:
                    scene_frames = self.velocity.sample_scene_reset_frames(num_envs)
                    velocity_frames = torch.where(self.on_scene, scene_frames, velocity_frames)
                frames = torch.where(self.is_velocity_world, velocity_frames, frames)
                bins = torch.where(self.is_velocity_world, motion.frame_bin[velocity_frames], bins)
        else:
            bins = motion.frame_bin[frames]
        state = motion.reference_state(frames)
        if self.velocity is not None:  # velocity resets on the ground (VelocityTaskCfg.reset_on_ground)
            lowered = state.base_pos.clone()
            lowered[:, 2] -= torch.where(self.is_velocity_world, self.velocity.reset_height_offset[frames], 0.0)
            state.base_pos = lowered
        if self.terrain_sensing is not None:
            # A tracking episode stands at its clip's origin (the scene of a clip on terrain); before the reset, which
            # places the robot relative to the origins
            # (the scene worlds too: they play a clip on terrain where its tracking episodes do)
            clip_origin = self.clip_origin[motion.clip_of_frame[frames]]
            on_clip_origin = (mask & (~self.is_velocity_world | self.on_scene)).unsqueeze(-1)
            self.terrain_origin.copy_(torch.where(on_clip_origin, clip_origin, self.terrain_origin))
            spawned = self._spawn_on_terrain(state)
            state = State.from_flat(
                torch.where((self.is_velocity_world & ~self.on_scene).unsqueeze(-1), spawned.flatten(), state.flatten())
            )
        if self.reset_noise is not None:
            state = add_reset_noise(state, self.reset_noise)
        state.joint_pos = torch.clamp(
            state.joint_pos, self.tracking.kinematics.joint_pos_lower, self.tracking.kinematics.joint_pos_upper
        )
        self.simulator.reset_worlds(mask, state)

        mask_column = mask.unsqueeze(-1)
        self.previous_joint_target.copy_(torch.where(mask_column, state.joint_pos, self.previous_joint_target))
        self.frame.copy_(torch.where(mask, frames, self.frame))
        self.episode_step.masked_fill_(mask, 0)
        self.previous_action.masked_fill_(mask_column, 0.0)
        self.start_bin.copy_(torch.where(mask, bins, self.start_bin))
        self.discounted_return.masked_fill_(mask, 0.0)
        self.undiscounted_return.masked_fill_(mask, 0.0)
        self.randomizer.reset(self.xi, mask)
        if self.velocity is not None:  # a new command source per episode
            if self.terrain_sensing is not None and self.has_free_commands:
                at_once = torch.rand(num_envs, device=self.device) < 0.5
                self.free_started.copy_(torch.where(mask, self.free_episode & at_once, self.free_started))
            command, from_reference = self._draw_command_source(frames)
            self.command.copy_(torch.where(mask_column, command, self.command))
            self.command_from_reference.copy_(
                torch.where(mask, from_reference & self.is_velocity_world, self.command_from_reference)
            )
            self.command_timer.copy_(torch.where(mask, self._command_steps(starting=True), self.command_timer))
        if self.terrain_sensing is not None:
            self._reset_terrain_episodes(mask, state)
            if self.has_arms:
                self.target_heading.copy_(torch.where(mask, self.spawn_axis, self.target_heading))
                self._hold_heading(state, mask)

    def _command_steps(self, starting: bool = False) -> int | torch.Tensor:
        """Control steps until the next command source: resample_steps; with free commands (num_envs,) steps:
        free_command_steps for a free command, 100 to 250 for the walk onto the obstacle (``starting`` an episode)."""
        steps = self.velocity.cfg.resample_steps
        if self.terrain_sensing is None or not self.has_free_commands:
            return steps
        steps = torch.where(self.free_started, self.terrain_cfg.free_command_steps, steps)
        if starting:
            walk = torch.randint_like(self.command_timer, 100, 251)
            steps = torch.where(self.free_episode & ~self.free_started, walk, steps)
        return steps

    def _reset_terrain_episodes(self, mask: torch.Tensor, state: State):
        self.scan_errors.replace(mask, self.terrain_sensing.draw_errors(self.num_envs))
        self.progress.reset(mask, state)

    # ------------------------------------------------------------------ observation
    def observe(self) -> torch.Tensor:
        """(num_envs, observation dim) policy observation of the current state (noisy when randomized)."""
        observation = self.tracking.compute_observation(
            self.simulator.read_state(), self.previous_action, self.xi, self.frame
        )
        if self.velocity is not None:  # velocity worlds: no reference orientation
            observation = self.observation.without_reference(observation, self.is_velocity_world)
        return self.observation.add_noise(observation) if self.randomize else observation

    def policy_scan(self) -> torch.Tensor:
        """(num_envs, scan dim) the policy's height scan (with a terrain): the deployed scan's errors when
        randomized, else exact."""
        state = self.simulator.read_state()
        if not self.randomize:
            return self.terrain_sensing.scan(state, self.terrain_origin)
        return self.terrain_sensing.noisy_scan(state, self.terrain_origin, self.scan_errors)

    # ------------------------------------------------------------------ step
    def step(self, action: torch.Tensor) -> Transition:
        """Apply ``action`` (num_envs, num_joints) for one control step and label the transition. The finished episodes
        are not reset here (``end_episodes``)."""
        state = self.simulator.read_state()
        terrain_origin = self.terrain_origin.clone() if self.terrain_sensing is not None else None
        frame, xi = self.frame.clone(), self.xi.clone()
        previous_action, episode_step = self.previous_action.clone(), self.episode_step.clone()
        joint_target = (
            self.simulator.default_joint_pos + self.layout.get(xi, "joint_offset") + self.action_scale * action
        )
        self.simulator.step(joint_target, self.previous_joint_target, self.randomizer.delay(xi))
        next_state = self.simulator.read_state()

        next_frame = frame + 1
        clip_end = self.motion.clip_end_of(frame)
        if self.velocity is not None:
            # Velocity worlds: the frame pointer only drives the reference command; it stops at the clip end
            next_frame = torch.where(self.is_velocity_world, torch.minimum(next_frame, clip_end), next_frame)
        reward = self.tracking.reward(next_state, next_frame, action, previous_action, with_contact=False)
        terminated = self.tracking.termination(next_state, next_frame)
        timeout = (next_frame >= clip_end) | (episode_step + 1 >= self.max_episode_steps)
        command = command_from_reference = None
        if self.velocity is not None:
            # Velocity worlds: reward of the command the policy saw, fall-only termination, no end at the clip end
            command, command_from_reference = self.command.clone(), self.command_from_reference.clone()
            worlds = slice(self.num_tracking_envs, None)
            velocity_reward = self.velocity.reward(
                next_state.select(worlds), action[worlds], previous_action[worlds], command[worlds],
                terrain_origin[worlds] if terrain_origin is not None else None,
            )  # fmt: skip
            reward = torch.cat((reward[: self.num_tracking_envs], velocity_reward))
            base_height = None
            if self.terrain_sensing is not None:
                base_height = self.terrain_sensing.base_height(next_state, terrain_origin)
                self.progress.advance(next_state, command)
            fell = self.velocity.fall(next_state, base_height)
            terminated = torch.where(self.is_velocity_world, fell, terminated)
            velocity_timeout = episode_step + 1 >= self.max_episode_steps
            if self.terrain_sensing is not None:  # a scene world's episode ends with its clip
                velocity_timeout = velocity_timeout | (self.on_scene & (next_frame >= clip_end))
            timeout = torch.where(self.is_velocity_world, velocity_timeout, timeout)
            self._advance_commands(next_frame)
            if self.terrain_sensing is not None and self.has_arms:
                self._hold_heading(next_state, self.on_stairs)
        done = terminated | timeout
        cut = done
        if self.randomizer.push_enabled:  # a pushed transition is cut too: the world model cannot predict the kick
            cut = done | self.randomizer.push(done)

        self.previous_joint_target.copy_(joint_target)
        self.discounted_return += (self.gamma ** episode_step.float()) * reward
        self.undiscounted_return += reward
        self.frame.copy_(next_frame)
        self.episode_step.copy_(episode_step + 1)
        self.previous_action.copy_(action)
        if self.curriculum is None:
            self.evaluation_failed |= terminated & ~self.evaluation_done
            self.evaluation_done |= done
        return Transition(
            state=state,
            action=action.clone(),
            previous_action=previous_action,
            frame=frame,
            next_state=next_state,
            reward=reward,
            terminated=terminated,
            done=done,
            episode_step=episode_step,
            xi=xi,
            cut=cut,
            command=command,
            command_from_reference=command_from_reference,
            terrain_origin=terrain_origin,
        )

    def _hold_heading(self, state: State, mask: torch.Tensor):
        """Worlds on an arm (``on_arms``) where ``mask`` (num_envs,): vy command 0 and a yaw-rate command that holds
        ``target_heading`` from the heading of ``state`` (in place; the vx command is kept)."""
        error = wrap_angle(self.target_heading - heading_angle(state.base_rot))
        if self.stairs_command_range is not None:
            low, high = self.stairs_command_range[0][2], self.stairs_command_range[1][2]
        else:
            low, high = self.velocity.command_low[2], self.velocity.command_high[2]
        yaw_rate = (self.terrain_cfg.stairs.narrow_heading_gain * error).clamp(low, high)
        held = torch.stack((self.command[:, 0], torch.zeros_like(yaw_rate), yaw_rate), -1)
        self.command.copy_(torch.where((mask & self.on_arms()).unsqueeze(-1), held, self.command))

    def _advance_commands(self, next_frame: torch.Tensor):
        """Command of the next step (velocity worlds, in place): a new source every resample_steps steps and when a
        reference command reaches the clip end; a reference command follows the frame pointer."""
        velocity = self.velocity
        timer = self.command_timer - 1
        redraw = (timer <= 0) | (self.command_from_reference & velocity.at_clip_end(next_frame))
        if self.terrain_sensing is not None and self.has_free_commands:
            self.free_started.logical_or_(redraw & self.free_episode)
        new_command, new_from_reference = self._draw_command_source(next_frame)
        from_reference = torch.where(redraw, new_from_reference, self.command_from_reference) & self.is_velocity_world
        command = torch.where(redraw.unsqueeze(-1), new_command, self.command)
        self.command.copy_(torch.where(from_reference.unsqueeze(-1), velocity.reference_command[next_frame], command))
        self.command_from_reference.copy_(from_reference)
        self.command_timer.copy_(torch.where(redraw, self._command_steps(), timer))

    def end_episodes(self, transition: Transition) -> dict[str, torch.Tensor]:
        """Training: update the reset curriculum with the finished tracking episodes and reset the finished worlds.
        Returns sums over the episodes that ended in this step (device scalars: no host sync), for ``tracking`` and
        ``velocity``: ``<task>_ended`` their number, ``<task>_length``, ``<task>_return`` (each normalized by its
        maximum, length x max step reward), ``<task>_terminated``; with a terrain, ``stairs_refused``: the velocity
        episodes that refused their staircase."""
        done, terminated = transition.done, transition.terminated
        length = self.episode_step.float()
        tracking_ended = done & ~self.is_velocity_world
        self.curriculum.update(
            tracking_ended,
            self.start_bin,
            transition.frame,
            terminated,
            self.discounted_return,
            self.undiscounted_return,
            length,
        )
        tasks = [("tracking", tracking_ended, MAX_STEP_REWARD)]
        if self.velocity is not None:
            tasks.append(("velocity", done & self.is_velocity_world, self.velocity.cfg.max_step_reward))
        statistics = {}
        for task, ended, max_step_reward in tasks:
            weight = ended.float()
            statistics[f"{task}_ended"] = weight.sum()
            statistics[f"{task}_length"] = (length * weight).sum()
            statistics[f"{task}_return"] = (self.undiscounted_return / (length * max_step_reward) * weight).sum()
            statistics[f"{task}_terminated"] = (terminated.float() * weight).sum()
        if self.terrain_sensing is not None:
            statistics["stairs_refused"] = self._move_between_levels(transition).float().sum()
        self.reset(done)
        return statistics

    def _move_between_levels(self, transition: Transition) -> torch.Tensor:
        """Terrain curriculum of the finished velocity episodes (up: crossed the staircase; down: fell before, or
        refused it with ``demote_refusals``). Returns the refusals (num_envs,)."""
        stairs = self.terrain_cfg.stairs
        done = transition.done & self.is_velocity_world
        move_up = self.progress.crossed(stairs)
        refused = self.progress.refused(stairs, done & ~transition.terminated) & self.on_stairs
        move_down = transition.terminated & ~move_up
        if stairs.demote_refusals:
            move_down = move_down | refused
        if not self.has_free_commands:
            self.terrain_curriculum.update(done, move_up, move_down)
            return refused
        # A free episode leaves the level as it is; the next episode's kind is drawn here, with its spawn level
        refused = refused & ~self.free_episode
        move_up, move_down = move_up & ~self.free_episode, move_down & ~self.free_episode
        free = self.on_stairs & (torch.rand(self.num_envs, device=self.device) < self.terrain_cfg.free_command_share)
        self.free_episode.copy_(torch.where(done, free, self.free_episode))
        self.terrain_curriculum.update(done, move_up, move_down, easier=self.free_episode)
        return refused
