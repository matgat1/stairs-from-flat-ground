"""Velocity-command task (SuperMimic paper §4.5, Appendices B and G: the RL-trained velocity encoder).

A command (vx, vy, wz) is the target planar base velocity in the heading frame of the base and the target world yaw
rate. The task has its own encoder, reward (Table A.6), fall-only termination and critic; it shares the decoder and the
world model with motion tracking.

Command sources, redrawn at every reset and every ``resample_steps`` control steps:
* reference (probability ``reference_probability``): the mean base velocity of the reference clip around a frame
  pointer that keeps advancing along the clip; when the clip ends, the source switches to
* random: a command drawn uniformly from the ranges, zero (standing) with probability ``stand_probability``, held.

Velocity worlds reset to reference states (uniformly over the "upright" reset bins: crawls and deep crouches would count
as falls), but they do not track the reference pose.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stairs_from_flat_ground.core.height_map import HeightMap
from stairs_from_flat_ground.core.kinematics import BodyStates, Kinematics
from stairs_from_flat_ground.core.rotations import matvec3, yaw_mat
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.motion.library import CONTROL_DT, MotionLibrary
from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.tasks.observation import ProprioceptiveObservation


@dataclass(frozen=True)
class VelocityTaskCfg:
    """Commands, reward and termination of the velocity task (paper Appendix G, Table A.6)."""

    command_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    """Ranges of the random commands: vx, vy [m/s] (heading frame), wz [rad/s]."""
    fall_height: float
    """Base height below which the robot has fallen [m]."""
    reference_probability: float = 0.5
    stand_probability: float = 0.1
    resample_steps: int = 250
    """Control steps between two command draws (5 s)."""
    reference_window: int = 25
    """Frames of the centered mean of a reference command."""
    # Reward weights (each term is multiplied by CONTROL_DT)
    lin_vel_weight: float = 2.0
    lin_vel_denominator: float = 0.25
    """exp(-|v_xy - v_command|^2 / lin_vel_denominator)."""
    yaw_rate_weight: float = 2.0
    yaw_rate_denominator: float = 0.5
    """exp(-(wz - wz_command)^2 / yaw_rate_denominator)."""
    action_rate_weight: float = -0.3
    joint_limit_weight: float = -2.0
    lean_weight: float = -4.0
    """Penalty on sin^2 of the torso's sideways lean in the heading frame."""
    torso_rate_weight: float = -0.05
    """Penalty on the torso's roll and pitch rates."""
    scene_exclude_prefix: str = ""
    """Clips on terrain never played by the velocity worlds: names starting with this (empty: none excluded)."""
    progress_weight: float = 0.0
    """Weight (<= 0) of the relative progress deficit: the share of the commanded planar speed missing along the command
    direction, clamp(relu(-(v - v_command) . u) / |v_command|, max=1), u = v_command / |v_command| (standing still = 1
    whatever the speed; 0 below progress_min_command). 0: off."""
    overspeed_weight: float = 0.0
    """Weight (<= 0) of the relative overspeed: as the progress deficit, when faster than the command. 0: off."""
    progress_min_command: float = 0.1
    """Planar command speed below which the progress deficit is 0 [m/s]."""
    # Riser clearance (with a terrain; 0 = off): a foot moving horizontally faster than riser_min_speed towards higher
    # terrain (the terrain within riser_lookahead along its velocity is > 1 cm above the highest under its sole) must
    # keep its lowest sole point riser_clearance_margin above that terrain:
    #   sum_feet relu(riser top + margin - lowest sole point) |v_xy|  (0 on flat ground and going down)
    riser_clearance_weight: float = 0.0
    riser_clearance_margin: float = 0.05
    riser_lookahead: float = 0.2
    """Look-ahead along the foot's horizontal velocity [m] (below one tread: never two risers ahead)."""
    riser_min_speed: float = 0.2
    # Sole penetration (with a terrain; 0 = off): depth of the sole points inside the steps, each step enlarged by
    # sole_penetration_margin in front of its riser (towards lower terrain; not above its top), summed over the sole
    # points of both feet. Margin 0: the steps themselves (a toe in a riser). A point below the terrain height at its
    # xy by more than sole_penetration_tolerance is inside the step; a point with a higher terrain within the margin
    # ahead along the foot heading is in the margin. Its depth is the shorter way out: up to the step top (vertical) or
    # back along the foot heading to margin before the riser face (horizontal). Differentiable in both directions.
    # No penetration on a slope: its cells, higher and higher ahead of the foot, would count as risers.
    sole_penetration_weight: float = 0.0
    sole_penetration_margin: float = 0.0
    """Distance the sole must keep from a riser face below its top [m] (0: no contact with the riser only)."""
    sole_penetration_tolerance: float = 0.005
    """Depth below the terrain height not counted [m] (contact penetration, height-map cell at a riser edge)."""
    # Reset poses on the ground: many retargeted clips float 2-3 cm above the ground as a whole, and their jumps, skips
    # and cartwheels put both feet in the air. With reset_on_ground, the frames whose lowest sole point is more than
    # reset_flight_height above the clip's own floor (5 % quantile of that point over the clip) are not reset frames,
    # and the others start lowered so that their lowest sole point is on the ground (never raised).
    reset_on_ground: bool = False
    """False: the reference base height as is."""
    reset_flight_height: float = 0.05
    """Lowest sole point above the clip's floor beyond which a frame is in flight [m] (reset_on_ground)."""
    # Foot terms (not in the paper; 0 = off), from the forward kinematics of the state, so differentiable through the
    # world model. h = foot origin height above flat standing.
    #   clearance: sum_feet relu(swing_clearance_height - h)^2 |v_xy|  (a foot moving horizontally must be lifted)
    #   slip: sum_feet sigmoid((slip_margin - h) / slip_width) |v_xy|^2  (no horizontal motion near the ground)
    swing_clearance_weight: float = 0.0
    swing_clearance_height: float = 0.08
    foot_slip_weight: float = 0.0
    foot_slip_margin: float = 0.01
    foot_slip_width: float = 0.005
    fall_tilt: float = 0.7
    """Fall when 1 - (z of the base z axis) exceeds this (~72 deg of tilt)."""

    @classmethod
    def for_robot(cls, robot: RobotCfg, **overrides) -> VelocityTaskCfg:
        """The robot's command ranges, fall height and swing clearance height, with ``overrides``."""
        defaults = {
            "command_range": robot.velocity_command_range,
            "fall_height": robot.fall_height,
            "swing_clearance_height": robot.swing_clearance_height,
        }
        return cls(**{**defaults, **{key: value for key, value in overrides.items() if value is not None}})

    @property
    def max_step_reward(self) -> float:
        return (self.lin_vel_weight + self.yaw_rate_weight) * CONTROL_DT

    @property
    def command_scale(self) -> tuple[float, float, float]:
        """Normalization of the command at the encoder input: the largest magnitude of each range (1 for a range fixed
        at zero, e.g. vy and wz of a vx-only task: that input then stays 0 instead of 0 / 0)."""
        return tuple(max(abs(low), abs(high)) or 1.0 for low, high in self.command_range)


def reference_commands(motion: MotionLibrary, window: int) -> torch.Tensor:
    """(num_frames, 3) reference command of every frame: centered ``window``-frame mean (cut at the clip boundaries) of
    the base velocity in the heading frame of each frame (vx, vy) and of the world yaw rate."""
    heading = yaw_mat(motion.base_rot)
    raw = torch.cat((matvec3(heading.transpose(-1, -2), motion.base_lin_vel)[:, :2], motion.base_ang_vel[:, 2:3]), -1)
    commands = torch.zeros_like(raw)
    half = window // 2
    for clip in range(motion.num_clips):
        start, end = int(motion.clip_start[clip]), int(motion.clip_end[clip]) + 1
        # Window means from a cumulative sum: sum(lower..upper) = cumulative[upper] - cumulative[lower]
        cumulative = torch.cat((torch.zeros(1, 3, device=raw.device), raw[start:end].cumsum(0)))
        index = torch.arange(end - start, device=raw.device)
        lower, upper = (index - half).clamp(min=0), (index + window - half).clamp(max=end - start)
        commands[start:end] = (cumulative[upper] - cumulative[lower]) / (upper - lower).unsqueeze(-1).float()
    return commands


def sole_grid(robot: RobotCfg, num_x: int, num_y: int, device: str) -> torch.Tensor:
    """(num_x x num_y, 3) points of the sole in the foot body frame, x-major (the last num_y: the toe's edge)."""
    assert robot.sole_extent is not None, f"{robot.name}: sole_extent unknown (foot terms on stairs)"
    (x_low, x_high), (y_low, y_high) = robot.sole_extent
    x = torch.linspace(x_low, x_high, num_x, device=device)
    y = torch.linspace(y_low, y_high, num_y, device=device)
    grid = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    return torch.cat((grid, torch.full_like(grid[:, :1], -robot.foot_flat_height)), -1)


class VelocityTask:
    def __init__(
        self,
        cfg: VelocityTaskCfg,
        robot: RobotCfg,
        motion: MotionLibrary,
        kinematics: Kinematics,
        observation: ProprioceptiveObservation,
        device: str,
    ):
        self.cfg = cfg
        self.robot = robot
        self.motion = motion
        self.kinematics = kinematics
        self.observation = observation
        self.device = device
        self.torso = robot.tracked_bodies.index(robot.torso_body)
        # Device tensor: indexing with a Python list copies host -> device, not allowed in a CUDA-graph capture
        self.feet = torch.tensor([robot.tracked_bodies.index(foot) for foot in robot.feet], device=device)
        self.foot_flat_height = robot.foot_penetration_height + 0.002
        self.height_map: HeightMap | None = None
        """Terrain of the riser clearance (``set_height_map``); None: flat ground."""
        if cfg.riser_clearance_weight or cfg.sole_penetration_weight:
            self.sole_points = sole_grid(robot, 4, 3, device)
            """(12, 3) sole points in the foot body frame."""
            self.lookahead_distances = torch.linspace(0.25, 1.0, 4, device=device) * cfg.riser_lookahead
            """(4,) distances of the look-ahead points along the foot velocity [m]."""
            self.retreat_distances = torch.arange(1, 9, device=device) * 0.02
            """(8,) distances back along the foot heading where a sole point inside a step looks for the riser face."""
            num_ahead = round(cfg.sole_penetration_margin / 0.005)
            self.ahead_distances = torch.arange(1, num_ahead + 1, device=device) * 0.005
            """(margin / 5 mm,) distances ahead along the foot heading where a sole point looks for a riser face
            within the margin (empty without a margin)."""
        self.command_low = torch.tensor([low for low, _ in cfg.command_range], device=device)
        self.command_high = torch.tensor([high for _, high in cfg.command_range], device=device)
        self.command_scale = torch.tensor(cfg.command_scale, device=device)
        self.reference_command = reference_commands(motion, cfg.reference_window)
        """(num_frames, 3) reference command of every frame."""
        self._set_reset_frames()

    def compile(self):
        """Replace the reward by its torch.compile'd version (fused kernels: simulator steps)."""
        self.reward = torch.compile(self.reward)

    def _set_reset_frames(self):
        """Frames velocity episodes start from: every frame (but a clip's last) of the bins whose reference base stays
        well clear of the fall condition (no crawl, deep crouch or lying down), clips on terrain excluded. The reference
        command follows the clip of the start frame: it never comes from a clip on terrain."""
        motion, cfg = self.motion, self.cfg
        # The standard fall condition, not cfg's: a looser one in training keeps the same start poses
        upright_frame = (motion.base_pos[:, 2] > self.robot.fall_height + 0.15) & (
            motion.base_rot[:, 2, 2] > 1 - VelocityTaskCfg.fall_tilt + 0.3
        )
        # A bin is upright if all its frames are
        upright_bin = torch.ones(motion.num_bins, dtype=torch.int32, device=self.device)
        upright_bin = upright_bin.scatter_reduce(0, motion.frame_bin, upright_frame.int(), reduce="amin").bool()
        is_clip_end = torch.zeros(motion.num_frames, dtype=torch.bool, device=self.device)
        is_clip_end[motion.clip_end] = True
        # Not from a clip on terrain: the velocity worlds walk on the stair grid, not on the clip's scene
        start_frame = upright_bin[motion.frame_bin] & ~is_clip_end & ~motion.frame_on_terrain
        # Reset poses on the ground (VelocityTaskCfg.reset_on_ground): flight frames excluded, the others lowered
        self.reset_height_offset = torch.zeros(motion.num_frames, device=self.device)
        """(num_frames,) height the base of a velocity reset at each frame is lowered by [m] (0 on terrain clips)."""
        if cfg.reset_on_ground:
            lowest = self.lowest_sole_height(motion.body_pos[:, self.feet], motion.body_rot[:, self.feet])
            clip_floor = torch.zeros_like(lowest)
            for clip in range(len(motion.clip_names)):
                in_clip = motion.clip_of_frame == clip
                clip_floor[in_clip] = lowest[in_clip].quantile(0.05)
            in_flight = lowest > clip_floor + cfg.reset_flight_height
            start_frame = start_frame & ~in_flight
            self.reset_height_offset = torch.where(motion.frame_on_terrain, 0.0, torch.relu(lowest))
        self.reset_frames = start_frame.nonzero().squeeze(-1)
        assert len(self.reset_frames) > 0, "velocity task: no upright reference frame to reset to"
        self.num_upright_bins = int(upright_bin.sum())
        # Frames of the clips on terrain: for the velocity worlds playing them on their scenes (TerrainCfg.scene_share)
        scene_frame = upright_bin[motion.frame_bin] & ~is_clip_end & motion.frame_on_terrain
        if cfg.scene_exclude_prefix:
            excluded = [name.startswith(cfg.scene_exclude_prefix) for name in motion.clip_names]
            scene_frame = scene_frame & ~torch.tensor(excluded, device=self.device)[motion.clip_of_frame]
        self.scene_reset_frames = scene_frame.nonzero()
        self.scene_reset_frames = self.scene_reset_frames.squeeze(-1)

    # ------------------------------------------------------------------ commands
    def lowest_sole_height(self, foot_pos: torch.Tensor, foot_rot: torch.Tensor) -> torch.Tensor:
        """(...) height of the lowest sole corner of the feet [m] from foot body positions (..., feet, 3) and
        orientations (..., feet, 3, 3) (the foot origin minus foot_flat_height without the robot's sole_extent)."""
        flat_height = self.robot.foot_flat_height
        if self.robot.sole_extent is None:
            return (foot_pos[..., 2] - flat_height).amin(-1)
        (x_low, x_high), (y_low, y_high) = self.robot.sole_extent
        corners = torch.tensor(
            [[x, y, -flat_height] for x in (x_low, x_high) for y in (y_low, y_high)], device=foot_pos.device
        )  # (4, 3) in the foot body frame
        corner_z = foot_pos[..., 2:3] + torch.einsum("...ij,pj->...pi", foot_rot, corners)[..., 2]  # (..., feet, 4)
        return corner_z.amin((-1, -2))

    def reset_state(self, frames: torch.Tensor) -> State:
        """Reference state of velocity resets at ``frames`` (num,): lowered by ``reset_height_offset``."""
        state = self.motion.reference_state(frames)
        lowered = state.base_pos.clone()
        lowered[:, 2] -= self.reset_height_offset[frames]
        state.base_pos = lowered
        return state

    def sample_reset_frames(self, num: int) -> torch.Tensor:
        """Reset frames, uniform over the upright bins (fixed size, no host sync)."""
        index = (torch.rand(num, device=self.device) * len(self.reset_frames)).long()
        return self.reset_frames[index.clamp(max=len(self.reset_frames) - 1)]

    def sample_scene_reset_frames(self, num: int) -> torch.Tensor:
        """Reset frames of the clips on terrain, uniform over their upright frames (fixed size, no host sync)."""
        index = (torch.rand(num, device=self.device) * len(self.scene_reset_frames)).long()
        return self.scene_reset_frames[index.clamp(max=len(self.scene_reset_frames) - 1)]

    def set_forward_limit(self, vx_max: float):
        """Upper bound of the random forward commands (VelocityCfg.forward_ramp), in place: the collection's CUDA graph
        reads command_high. command_scale keeps the full range."""
        self.command_high[0].fill_(vx_max)

    def sample_random_commands(
        self, num: int, low: torch.Tensor | None = None, high: torch.Tensor | None = None,
        stand_probability: float | None = None,
    ) -> torch.Tensor:  # fmt: skip
        """(num, 3) random commands, uniform in [low, high] (3,) (default: the task's range), zero with
        stand_probability (default: the task's)."""
        low = self.command_low if low is None else low
        high = self.command_high if high is None else high
        uniform = torch.rand(num, 3, device=self.device) * (high - low) + low
        stand_probability = self.cfg.stand_probability if stand_probability is None else stand_probability
        stand = torch.rand(num, 1, device=self.device) < stand_probability
        return torch.where(stand, 0.0, uniform)

    def at_clip_end(self, frames: torch.Tensor) -> torch.Tensor:
        return frames >= self.motion.clip_end_of(frames)

    def draw_command_source(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A new command source for worlds at frames ``frames`` (num,): the command (num, 3) and whether it is read
        from the reference (num,)."""
        num = frames.shape[0]
        from_reference = (torch.rand(num, device=self.device) < self.cfg.reference_probability) & ~self.at_clip_end(
            frames
        )
        command = torch.where(
            from_reference.unsqueeze(-1), self.reference_command[frames], self.sample_random_commands(num)
        )
        return command, from_reference

    def normalize_command(self, command: torch.Tensor) -> torch.Tensor:
        return command / self.command_scale

    # ------------------------------------------------------------------ policy inputs
    def compute_observation(self, state: State, previous_action: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        """Noise-free observation (no reference: the relative orientation is the identity)."""
        return self.observation.compute(state, previous_action, xi, None)

    # ------------------------------------------------------------------ reward and termination
    def tracking_errors(self, state: State, command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Planar base velocity in the heading frame minus the command (..., 2) and yaw-rate error (...)."""
        heading_lin_vel = matvec3(yaw_mat(state.base_rot).transpose(-1, -2), state.base_lin_vel)[..., :2]
        return heading_lin_vel - command[..., :2], state.base_ang_vel[..., 2] - command[..., 2]

    def set_height_map(self, height_map: HeightMap):
        """The terrain of the riser clearance and the sole penetration (with ``--use-terrain``)."""
        assert height_map.tilted is None or not self.cfg.riser_clearance_weight, (
            "riser clearance: it would take the slopes for risers"
        )
        self.height_map = height_map

    def reward(
        self,
        state: State,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        command: torch.Tensor,
        terrain_origin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reward of one step (Table A.6, multiplied by CONTROL_DT). ``terrain_origin`` (..., 3): world position the
        states are relative to (riser clearance)."""
        return self.reward_terms(state, action, previous_action, command, terrain_origin)[0]

    def reward_terms(
        self,
        state: State,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        command: torch.Tensor,
        terrain_origin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The reward and its terms (for logging)."""
        cfg = self.cfg
        lin_vel_error, yaw_rate_error = self.tracking_errors(state, command)
        lin_vel_reward = torch.exp(-(lin_vel_error**2).sum(-1) / cfg.lin_vel_denominator)
        yaw_rate_reward = torch.exp(-(yaw_rate_error**2) / cfg.yaw_rate_denominator)
        bodies = self.kinematics.forward(state)
        heading_transposed = yaw_mat(state.base_rot).transpose(-1, -2)
        torso_z_axis = matvec3(heading_transposed, bodies.rot[..., self.torso, :, 2])  # in the heading frame
        # sin^2 of the sideways lean: lateral component of the torso z axis in the (lateral, vertical) plane
        lean = torso_z_axis[..., 1] ** 2 / (torso_z_axis[..., 1] ** 2 + torso_z_axis[..., 2] ** 2).clamp(min=1e-6)
        torso_ang_vel = matvec3(heading_transposed, bodies.ang_vel[..., self.torso, :])
        torso_rate = torso_ang_vel[..., 0] ** 2 + torso_ang_vel[..., 1] ** 2
        action_rate = ((action - previous_action) ** 2).sum(-1)
        joint_limit = (
            torch.relu(state.joint_pos - self.kinematics.joint_pos_upper)
            + torch.relu(self.kinematics.joint_pos_lower - state.joint_pos)
        ).sum(-1)
        reward = (
            cfg.lin_vel_weight * lin_vel_reward
            + cfg.yaw_rate_weight * yaw_rate_reward
            + cfg.action_rate_weight * action_rate
            + cfg.joint_limit_weight * joint_limit
            + cfg.lean_weight * lean
            + cfg.torso_rate_weight * torso_rate
        ) * CONTROL_DT
        terms = {"lin": lin_vel_reward, "yaw": yaw_rate_reward, "lean": lean, "torso_rate": torso_rate}
        if cfg.progress_weight:
            deficit = self.progress_deficit(lin_vel_error, command)
            reward = reward + cfg.progress_weight * deficit * CONTROL_DT
            terms.update(progress=deficit)
        if cfg.overspeed_weight:
            overspeed = self.progress_deficit(-lin_vel_error, command)  # opposite error: the excess, not the deficit
            reward = reward + cfg.overspeed_weight * overspeed * CONTROL_DT
            terms.update(overspeed=overspeed)
        if cfg.riser_clearance_weight and self.height_map is not None and terrain_origin is not None:
            riser = self.riser_clearance(bodies, terrain_origin)
            reward = reward + cfg.riser_clearance_weight * riser * CONTROL_DT
            terms.update(riser=riser)
        if cfg.sole_penetration_weight and self.height_map is not None and terrain_origin is not None:
            penetration = self.sole_penetration(bodies, terrain_origin)
            reward = reward + cfg.sole_penetration_weight * penetration * CONTROL_DT
            terms.update(penetration=penetration)
        if cfg.swing_clearance_weight or cfg.foot_slip_weight:
            clearance, slip = self.foot_penalties(bodies)
            reward = reward - (cfg.swing_clearance_weight * clearance + cfg.foot_slip_weight * slip) * CONTROL_DT
            terms.update(foot_clear=clearance, foot_slip=slip)
        return reward, terms

    def progress_deficit(
        self,
        lin_vel_error: torch.Tensor,
        command: torch.Tensor,
        min_command: float | None = None,
        relative: bool = True,
    ) -> torch.Tensor:
        """(...) progress deficit (VelocityTaskCfg.progress_weight) from the planar velocity error (..., 2) and the
        command (..., 3), both in the heading frame: the share of the commanded speed missing or, not ``relative``, the
        speed missing [m/s]. 0 for commands below ``min_command`` [m/s] (None: cfg.progress_min_command)."""
        min_command = self.cfg.progress_min_command if min_command is None else min_command
        speed = command[..., :2].norm(dim=-1)
        direction = command[..., :2] / speed.clamp(min=1e-6).unsqueeze(-1)
        deficit = torch.relu(-(lin_vel_error * direction).sum(-1))
        if relative:
            deficit = torch.clamp(deficit / speed.clamp(min=1e-6), max=1.0)
        return torch.where(speed > min_command, deficit, 0.0)

    def riser_clearance(self, bodies: BodyStates, terrain_origin: torch.Tensor) -> torch.Tensor:
        """(...) riser clearance deficit times foot speed, summed over the feet (VelocityTaskCfg). Differentiable
        through the sole heights and the foot speeds (the height map is piecewise constant)."""
        cfg = self.cfg
        foot_pos = bodies.pos[..., self.feet, :] + terrain_origin.unsqueeze(-2)  # (..., num_feet, 3) world
        foot_rot = bodies.rot[..., self.feet, :, :]
        sole = foot_pos.unsqueeze(-2) + matvec3(foot_rot.unsqueeze(-3), self.sole_points)  # (..., feet, points, 3)
        velocity = bodies.lin_vel[..., self.feet, :2]
        speed = torch.sqrt((velocity**2).sum(-1) + 1e-6)  # smooth |v_xy|
        direction = (velocity / speed.unsqueeze(-1)).detach()
        highest_under = self.height_map.height(sole[..., :2]).max(-1).values  # (..., num_feet)
        # (..., feet, samples, points, 2): the sole moved along the foot velocity by each look-ahead distance
        offsets = self.lookahead_distances[:, None, None] * direction[..., None, None, :]
        ahead = sole[..., None, :, :2].detach() + offsets
        riser_top = self.height_map.height(ahead).flatten(-2).max(-1).values
        lowest_sole = sole[..., 2].min(-1).values
        towards_riser = (riser_top > highest_under + 0.01) & (speed > cfg.riser_min_speed)
        deficit = torch.relu(riser_top + cfg.riser_clearance_margin - lowest_sole)
        return torch.where(towards_riser, deficit * speed, 0.0).sum(-1)

    def sole_penetration(self, bodies: BodyStates, terrain_origin: torch.Tensor) -> torch.Tensor:
        """(...) depth of the sole points inside the steps enlarged by the margin [m], summed over the points of both
        feet (VelocityTaskCfg). A point inside a step: vertical way out = terrain height at the point - its z;
        horizontal = margin + distance back along the foot heading to the first look-back point (``retreat_distances``,
        2 cm apart) whose terrain is at or below the point's z (the riser face); when none is free within 16 cm, the
        vertical way alone. A point outside but with a higher terrain within the margin ahead (``ahead_distances``, 5 mm
        apart): horizontal = margin - distance to that riser face, vertical = its step top - z. The face locations are
        detached: the gradient moves the point back (horizontal) or up (vertical), whichever is shorter."""
        cfg = self.cfg
        tolerance, margin = cfg.sole_penetration_tolerance, cfg.sole_penetration_margin
        foot_pos = bodies.pos[..., self.feet, :] + terrain_origin.unsqueeze(-2)  # (..., num_feet, 3) world
        foot_rot = bodies.rot[..., self.feet, :, :]
        sole = foot_pos.unsqueeze(-2) + matvec3(foot_rot.unsqueeze(-3), self.sole_points)  # (..., feet, points, 3)
        sole_z = sole[..., 2]
        vertical = self.height_map.height(sole[..., :2]) - sole_z  # (..., feet, points); > 0 inside
        heading = foot_rot[..., :2, 0]  # foot x axis in the horizontal plane (..., feet, 2)
        heading = (heading / heading.norm(dim=-1, keepdim=True).clamp(min=1e-6)).detach().unsqueeze(-2)  # (.., f, 1, 2)
        sole_xy = sole[..., :2].detach()

        def along(distances: torch.Tensor, sign: float) -> torch.Tensor:
            """(..., feet, points, samples, 2) the points moved along (sign 1) or against (-1) the heading."""
            return sole_xy.unsqueeze(-2) + sign * distances[:, None] * heading.unsqueeze(-2)

        # Inside a step: back to the riser face (half a look-back step closer than the first free point)
        free = self.height_map.height(along(self.retreat_distances, -1.0)) <= sole_z.detach().unsqueeze(-1) + tolerance
        first_free = torch.where(free, self.retreat_distances, float("inf")).min(-1).values - 0.01
        face_xy = sole_xy - first_free.clamp(max=1.0).unsqueeze(-1) * heading
        back = ((sole[..., :2] - face_xy) * heading).sum(-1)  # distance past the face (..., feet, points)
        inside_depth = torch.where(free.any(-1), torch.minimum(vertical, margin + back), vertical)
        inside = vertical > tolerance
        has_slopes = self.height_map.tilted is not None
        if has_slopes:
            on_slope = self.height_map.on_slope(sole_xy)
            inside = inside & ~on_slope
        depth = torch.where(inside, torch.relu(inside_depth), 0.0)
        if len(self.ahead_distances):
            # In the margin: a higher terrain within the margin ahead (the face half a sample before the first one)
            ahead_xy = along(self.ahead_distances, 1.0)
            ahead_height = self.height_map.height(ahead_xy)  # (..., feet, points, samples)
            blocked = ahead_height > sole_z.detach().unsqueeze(-1) + tolerance
            if has_slopes:
                blocked = blocked & ~self.height_map.on_slope(ahead_xy) & ~on_slope.unsqueeze(-1)
            first_blocked = torch.where(blocked, self.ahead_distances, float("inf")).min(-1).values - 0.0025
            index = torch.where(blocked, torch.arange(blocked.shape[-1], device=blocked.device), blocked.shape[-1])
            top = ahead_height.gather(-1, index.min(-1, keepdim=True).values.clamp(max=blocked.shape[-1] - 1))
            face_xy = sole_xy + first_blocked.clamp(max=1.0).unsqueeze(-1) * heading
            to_face = ((face_xy - sole[..., :2]) * heading).sum(-1)  # distance to the face ahead
            margin_depth = torch.minimum(margin - to_face, top.squeeze(-1) - sole_z)
            in_margin = ~inside & blocked.any(-1)
            depth = torch.where(in_margin, torch.relu(margin_depth), depth)
        return depth.flatten(-2).sum(-1)

    def foot_penalties(self, bodies: BodyStates) -> tuple[torch.Tensor, torch.Tensor]:
        """Swing-clearance and slip penalties (VelocityTaskCfg), summed over the feet (...)."""
        cfg = self.cfg
        height = bodies.pos[..., self.feet, 2] - self.foot_flat_height  # (..., num_feet)
        speed_sq = (bodies.lin_vel[..., self.feet, :2] ** 2).sum(-1)  # squared horizontal foot speed
        speed = torch.sqrt(speed_sq + 1e-6)  # smooth |v_xy|: gradient defined at 0
        clearance = (torch.relu(cfg.swing_clearance_height - height) ** 2 * speed).sum(-1)
        near_ground = torch.sigmoid((cfg.foot_slip_margin - height) / cfg.foot_slip_width)
        slip = (near_ground * speed_sq).sum(-1)
        return clearance, slip

    def fall(self, state: State, base_height: torch.Tensor | None = None) -> torch.Tensor:
        """(...) bool: base too low or too tilted. ``base_height`` (...): height above the terrain under the base
        (None: flat ground, the base z)."""
        if base_height is None:
            base_height = state.base_pos[..., 2]
        return (base_height < self.cfg.fall_height) | (1 - state.base_rot[..., 2, 2] > self.cfg.fall_tilt)

    def soft_fall(self, state: State, base_height: torch.Tensor | None = None) -> torch.Tensor:
        """(...) differentiable fall probability of imagined steps (same smoothing as the tracking termination)."""
        if base_height is None:
            base_height = state.base_pos[..., 2]
        alive = (1 - torch.sigmoid((self.cfg.fall_height - base_height) / 0.02)) * (
            1 - torch.sigmoid((1 - state.base_rot[..., 2, 2] - self.cfg.fall_tilt) / 0.04)
        )
        return 1 - alive

    # ------------------------------------------------------------------ critic
    @staticmethod
    def critic_dim(num_joints: int, sim_context_dim: int, scan_dim: int = 0) -> int:
        return State.heading_invariant_dim(num_joints, scan_dim) + 3 + 1 + sim_context_dim

    def critic_input(
        self,
        state: State,
        command: torch.Tensor,
        from_reference: torch.Tensor,
        xi_normalized: torch.Tensor,
        scan: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Heading-invariant state (with ``scan``: the exact height scan in place of the base z), normalized command,
        reference-source flag (the command then changes along the clip), normalized xi."""
        features = state.heading_invariant_features(scan)
        return torch.cat(
            (
                features,
                self.normalize_command(command),
                from_reference.float().unsqueeze(-1),
                xi_normalized,
            ),
            -1,
        )
