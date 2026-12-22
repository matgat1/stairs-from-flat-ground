"""Motion-tracking task: follow the reference clip frame by frame (SuperMimic paper Appendix A).

The reward, the termination and the critic features are analytic functions of the state and of the reference frame,
shared by the simulator (labels of real transitions) and the imagination (differentiable, through the world model).
The goal of the policy is made of ``num_goal_frames`` future reference frames, ``goal_stride`` frames apart; with
``goal_base_position_error``, followed by the robot's base position error to the current reference frame (the only goal
feature that depends on the robot state).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stairs_from_flat_ground.core.kinematics import Kinematics
from stairs_from_flat_ground.core.rotations import mat_to_6d, matmul3, matvec3, rot_angle_sq, yaw_mat
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.motion.library import CONTROL_DT, MotionLibrary
from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.tasks.observation import ProprioceptiveObservation


@dataclass(frozen=True)
class TrackingRewardCfg:
    """Tracking reward (BeyondMimic's G1 values, not tuned for the R1)."""

    body_pos_std: float = 0.3
    """Each tracking term is exp(-error / std^2); tracked-body positions [m] (relative to the anchored reference)."""
    body_ori_std: float = 0.4
    """Tracked-body orientations [rad]."""
    body_lin_vel_std: float = 1.0
    """Tracked-body linear velocities [m/s]."""
    body_ang_vel_std: float = 3.14
    """Tracked-body angular velocities [rad/s]."""
    base_pos_std: float = 0.3
    """Base position [m] (world frame, not anchored: weight 0.5)."""
    base_ori_std: float = 0.4
    """Base orientation [rad] (weight 0.5)."""
    action_rate_weight: float = -0.1
    """Weight of |a_t - a_{t-1}|^2."""
    joint_limit_weight: float = -2.0
    """Weight of the joint positions beyond the soft limits [rad]."""
    soft_limit_factor: float = 0.9
    """Joint-limit penalty beyond this fraction of each joint range (around its middle)."""
    termination_height: float = 0.25
    """The episode ends when the base height differs from the reference's by more than this [m]..."""
    termination_tilt: float = 0.8
    """... or the z component of the base z axis differs by more than this."""
    soft_termination_height_width: float = 0.02
    """Imagination: termination probability sigmoid((height error - termination_height) / width) [m]..."""
    soft_termination_tilt_width: float = 0.04
    """... and the same for the tilt error."""
    foot_height_weight: float = 0.0
    """Training only (as the contact term; not in the simulator reward nor the evaluation): weight of
    exp(-mean over the feet of (reference foot height - foot height)^2 / foot_height_std^2). The heights are those of
    the clip frame (not anchored: the terrain of a clip on terrain is in that frame). The body position term weighs a
    foot height error little (mean over the tracked bodies, std 0.3 m). 0: off."""
    foot_height_std: float = 0.05
    """[m]."""
    velocity_in_robot_heading: bool = True
    """Rotate the reference body velocities by the heading offset that moves the reference bodies to the robot's base
    (as their positions and orientations), so that a heading offset is only scored by the base orientation term
    (SuperMimic release 5fb9229, mjlab #1274). False: BeyondMimic's, the velocities stay in the reference's world
    frame."""


MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT
"""Largest reward of one step (every tracking term at 1, no penalty)."""

BASE_POSITION_ERROR_DIM = 3
"""Size of the base position error at the end of the policy goal (``goal_base_position_error``)."""

BASE_POSITION_ERROR_CLIP = 1.0
"""Clip of each component of that error [m] (a robot that drifted further gets the same input)."""

MAX_CONTACT_REWARD = 2.0
"""Largest contact term (per foot: contact match 1 + foot speed 1), before its weight."""


class TrackingTask:
    def __init__(
        self,
        robot: RobotCfg,
        motion: MotionLibrary,
        kinematics: Kinematics,
        observation: ProprioceptiveObservation,
        num_goal_frames: int,
        reward: TrackingRewardCfg = TrackingRewardCfg(),
        contact_reward_weight: float = 0.0,
        goal_stride: int = 1,
        goal_base_position_error: bool = False,
    ):
        """``contact_reward_weight`` > 0 adds the InstantTrack contact term to the training reward (evaluation: 0).
        ``goal_stride``: frames between two goal frames (1: the next num_goal_frames frames).
        ``goal_base_position_error``: the policy goal ends with the base position error (``policy_goal``)."""
        assert goal_stride >= 1, "goal_stride: at least 1"
        self.motion = motion
        self.kinematics = kinematics
        self.observation = observation
        self.num_goal_frames = num_goal_frames
        self.goal_stride = goal_stride
        self.goal_base_position_error = goal_base_position_error
        self.reward_cfg = reward
        self.contact_reward_weight = contact_reward_weight
        self.feet = [robot.tracked_bodies.index(foot) for foot in robot.feet]
        self.foot_contact_height = robot.foot_contact_height
        limit_middle = (kinematics.joint_pos_lower + kinematics.joint_pos_upper) / 2
        limit_half_range = (kinematics.joint_pos_upper - kinematics.joint_pos_lower) / 2
        self.soft_joint_pos_lower = limit_middle - limit_half_range * reward.soft_limit_factor
        self.soft_joint_pos_upper = limit_middle + limit_half_range * reward.soft_limit_factor

    def compile(self):
        """Replace the per-step methods by torch.compile'd versions: fused kernels, far fewer launches per simulator
        step."""
        for name in ("compute_observation", "goal", "policy_goal", "reward", "termination"):
            setattr(self, name, torch.compile(getattr(self, name)))

    @property
    def max_training_step_reward(self) -> float:
        """Largest reward of one training step (contact term included): bound of the critic values."""
        return (
            MAX_STEP_REWARD
            + self.contact_reward_weight * MAX_CONTACT_REWARD * CONTROL_DT
            + self.reward_cfg.foot_height_weight * CONTROL_DT
        )

    # ------------------------------------------------------------------ policy inputs
    def compute_observation(self, state: State, previous_action: torch.Tensor, xi: torch.Tensor, frames: torch.Tensor):
        """Noise-free observation at reference frames ``frames`` (...)."""
        return self.observation.compute(state, previous_action, xi, self.motion.base_rot[frames])

    @property
    def goal_dim(self) -> int:
        """Size of the policy goal (``policy_goal``)."""
        reference_dim = self.num_goal_frames * (3 + 6 + 3 + 3 + 2 * self.motion.joint_pos.shape[-1])
        return reference_dim + (BASE_POSITION_ERROR_DIM if self.goal_base_position_error else 0)

    def policy_goal(self, frames: torch.Tensor, state: State | None) -> torch.Tensor:
        """(batch, goal_dim) goal of the policy: ``goal(frames)``, then with ``goal_base_position_error`` the base
        position error (reference base position at ``frames`` - robot base position, x y z) in the robot's heading
        frame, clipped to +-BASE_POSITION_ERROR_CLIP m. ``state`` None: error 0 (the robot on its reference, e.g. the
        latent alignment target of the velocity task)."""
        goal = self.goal(frames)
        if not self.goal_base_position_error:
            return goal
        if state is None:
            error = goal.new_zeros(goal.shape[0], BASE_POSITION_ERROR_DIM)
        else:
            heading_transposed = yaw_mat(state.base_rot).transpose(-1, -2)
            error = matvec3(heading_transposed, self.motion.base_pos[frames] - state.base_pos)
            error = error.clamp(-BASE_POSITION_ERROR_CLIP, BASE_POSITION_ERROR_CLIP)
        return torch.cat((goal, error), -1)

    def goal(self, frames: torch.Tensor) -> torch.Tensor:
        """(batch, reference goal dim) goal from the reference only: for each of the num_goal_frames future frames
        (frames + 1, + 1 + goal_stride, ...), in the heading frame of the current reference frame, base position offset
        (3), base orientation 6D (6), base linear and angular velocities in their own base frame (3 + 3), joint
        positions, joint velocities x 0.1."""
        motion = self.motion
        future = motion.future_frames(frames, self.num_goal_frames, self.goal_stride)  # (batch, num_goal_frames)
        heading_transposed = yaw_mat(motion.base_rot[frames]).transpose(-1, -2).unsqueeze(1)
        base_pos_offset = matvec3(heading_transposed, motion.base_pos[future] - motion.base_pos[frames].unsqueeze(1))
        base_orientation = mat_to_6d(matmul3(heading_transposed, motion.base_rot[future]))
        features = torch.cat(
            (
                base_pos_offset,
                base_orientation,
                motion.base_lin_vel_local[future],
                motion.base_ang_vel_local[future],
                motion.joint_pos[future],
                motion.joint_vel[future] * 0.1,
            ),
            -1,
        )  # (batch, num_goal_frames, 15 + 2 num_joints)
        return features.reshape(frames.shape[0], -1)

    # ------------------------------------------------------------------ reward and termination
    def _reference_bodies_anchored(
        self, state: State, frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reference tracked-body positions and orientations moved to the robot's base (x, y and heading; the height
        stays the reference's), as in BeyondMimic, and the heading offset (..., 3, 3) that does it."""
        motion = self.motion
        reference_base_pos, reference_base_rot = motion.base_pos[frames], motion.base_rot[frames]
        heading_offset = yaw_mat(matmul3(state.base_rot, reference_base_rot.transpose(-1, -2)))
        anchor = torch.cat((state.base_pos[..., :2], reference_base_pos[..., 2:3]), -1)
        body_pos = anchor.unsqueeze(-2) + matvec3(
            heading_offset.unsqueeze(-3), motion.body_pos[frames] - reference_base_pos.unsqueeze(-2)
        )
        body_rot = matmul3(heading_offset.unsqueeze(-3), motion.body_rot[frames])
        return body_pos, body_rot, heading_offset

    def reward(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        with_contact: bool = True,
        reference_still: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reward of one step (already multiplied by CONTROL_DT) of the robot in ``state`` against reference frames
        ``frames``. ``with_contact``: add the training-only terms, contact and foot height (if their weight is not 0).
        ``reference_still`` (...) bool: steps whose reference frame is held (imagination past the clip end): reference
        body velocities 0."""
        return self.reward_terms(state, frames, action, previous_action, with_contact, reference_still)[0]

    def reward_terms(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        with_contact: bool = True,
        reference_still: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The reward and its terms (for logging)."""
        cfg, motion = self.reward_cfg, self.motion
        bodies = self.kinematics.forward(state)
        reference_body_pos, reference_body_rot, heading_offset = self._reference_bodies_anchored(state, frames)
        reference_body_lin_vel, reference_body_ang_vel = motion.body_lin_vel[frames], motion.body_ang_vel[frames]
        if cfg.velocity_in_robot_heading:
            reference_body_lin_vel = matvec3(heading_offset.unsqueeze(-3), reference_body_lin_vel)
            reference_body_ang_vel = matvec3(heading_offset.unsqueeze(-3), reference_body_ang_vel)
        if reference_still is not None:
            moving = (~reference_still).float()[..., None, None]
            reference_body_lin_vel, reference_body_ang_vel = (
                moving * reference_body_lin_vel,
                moving * reference_body_ang_vel,
            )
        body_pos_error = ((reference_body_pos - bodies.pos) ** 2).sum(-1).mean(-1)
        body_ori_error = rot_angle_sq(reference_body_rot, bodies.rot).mean(-1)
        body_lin_vel_error = ((reference_body_lin_vel - bodies.lin_vel) ** 2).sum(-1).mean(-1)
        body_ang_vel_error = ((reference_body_ang_vel - bodies.ang_vel) ** 2).sum(-1).mean(-1)
        base_pos_error = ((motion.base_pos[frames] - state.base_pos) ** 2).sum(-1)
        base_ori_error = rot_angle_sq(motion.base_rot[frames], state.base_rot)
        tracking = (
            torch.exp(-body_pos_error / cfg.body_pos_std**2)
            + torch.exp(-body_ori_error / cfg.body_ori_std**2)
            + torch.exp(-body_lin_vel_error / cfg.body_lin_vel_std**2)
            + torch.exp(-body_ang_vel_error / cfg.body_ang_vel_std**2)
            + 0.5 * torch.exp(-base_pos_error / cfg.base_pos_std**2)
            + 0.5 * torch.exp(-base_ori_error / cfg.base_ori_std**2)
        )
        action_rate = ((action - previous_action) ** 2).sum(-1)
        joint_limit = (
            torch.relu(state.joint_pos - self.soft_joint_pos_upper)
            + torch.relu(self.soft_joint_pos_lower - state.joint_pos)
        ).sum(-1)
        reward = (tracking + cfg.action_rate_weight * action_rate + cfg.joint_limit_weight * joint_limit) * CONTROL_DT
        if with_contact and self.contact_reward_weight > 0:
            reward = reward + self.contact_reward_weight * self._contact_reward(bodies, frames) * CONTROL_DT
        foot_height_error = ((motion.body_pos[frames][..., self.feet, 2] - bodies.pos[..., self.feet, 2]) ** 2).mean(-1)
        if with_contact and cfg.foot_height_weight > 0:
            foot_height = torch.exp(-foot_height_error / cfg.foot_height_std**2)
            reward = reward + cfg.foot_height_weight * foot_height * CONTROL_DT
        terms = {
            "e_foot_height": foot_height_error,
            "track": tracking * CONTROL_DT,
            "e_body_pos": body_pos_error,
            "e_body_ori": body_ori_error,
            "e_body_lin_vel": body_lin_vel_error,
            "e_body_ang_vel": body_ang_vel_error,
            "e_base_pos": base_pos_error,
            "action_rate": action_rate,
            "joint_limit": joint_limit,
        }
        return reward, terms

    def _contact_reward(self, bodies, frames: torch.Tensor) -> torch.Tensor:
        """InstantTrack contact term, mean over the feet: a smooth contact indicator matched to the reference's contact,
        plus a low horizontal foot speed while the reference foot is down."""
        # Above the terrain under the reference foot (clips on terrain; 0 on flat ground): where the robot tracks the
        # reference, it stands on the same step
        foot_height = bodies.pos[..., self.feet, 2] - self.motion.reference_foot_floor[frames]
        # ~1 below foot_contact_height, ~0 above (5 mm smoothing)
        contact = torch.sigmoid((self.foot_contact_height - foot_height) / 0.005)
        reference_contact = self.motion.reference_foot_contact[frames]
        foot_speed_sq = (bodies.lin_vel[..., self.feet, :2] ** 2).sum(-1)
        per_foot = (1 - (contact - reference_contact) ** 2) + reference_contact * torch.exp(-foot_speed_sq / 0.3**2)
        return per_foot.mean(-1)

    def _termination_errors(self, state: State, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Base height error and tilt error (z component of the base z axis) to the reference."""
        height_error = (self.motion.base_pos[frames][..., 2] - state.base_pos[..., 2]).abs()
        tilt_error = (self.motion.base_rot[frames][..., 2, 2] - state.base_rot[..., 2, 2]).abs()
        return height_error, tilt_error

    def termination(self, state: State, frames: torch.Tensor) -> torch.Tensor:
        """(...) bool: the robot is too far from the reference (fell or about to)."""
        height_error, tilt_error = self._termination_errors(state, frames)
        return (height_error > self.reward_cfg.termination_height) | (tilt_error > self.reward_cfg.termination_tilt)

    def soft_termination(self, state: State, frames: torch.Tensor) -> torch.Tensor:
        """(...) differentiable termination probability of imagined steps (sigmoids instead of thresholds)."""
        height_error, tilt_error = self._termination_errors(state, frames)
        cfg = self.reward_cfg
        alive = (1 - torch.sigmoid((height_error - cfg.termination_height) / cfg.soft_termination_height_width)) * (
            1 - torch.sigmoid((tilt_error - cfg.termination_tilt) / cfg.soft_termination_tilt_width)
        )
        return 1 - alive

    # ------------------------------------------------------------------ critic
    def critic_dim(self, sim_context_dim: int) -> int:
        num_joints = self.motion.joint_pos.shape[-1]
        num_bodies = len(self.kinematics.tracked_index)
        features = State.heading_invariant_dim(num_joints) + num_joints + num_bodies * 3 + 3 + 6 + sim_context_dim
        return features + 1 + self.goal_dim  # + time left + goal

    def critic_input(
        self,
        state: State,
        frames: torch.Tensor,
        xi_normalized: torch.Tensor,
        goal: torch.Tensor,
        gamma: float,
        hold_last_frame: bool = False,
    ) -> torch.Tensor:
        """Critic input: heading-invariant state, joint error to the reference, tracked-body and base position errors in
        the heading frame, reference orientation relative to the base (6D), normalized xi, time left, goal.

        Time left: 1 - gamma^(steps to the clip end), the fraction of a constant reward's discounted sum still ahead
        (imagined returns stop at the clip end, as the evaluation does). ``hold_last_frame``: the imagined returns go on
        past the clip end (last frame held), the time left is 1 everywhere."""
        motion = self.motion
        heading_transposed = yaw_mat(state.base_rot).transpose(-1, -2)
        reference_base_pos, reference_base_rot = motion.base_pos[frames], motion.base_rot[frames]
        body_pos = self.kinematics.forward(state).pos
        reference_body_pos, _, _ = self._reference_bodies_anchored(state, frames)
        body_error = matvec3(heading_transposed.unsqueeze(-3), reference_body_pos - body_pos).flatten(-2)
        base_error = matvec3(heading_transposed, reference_base_pos - state.base_pos)
        relative_orientation = mat_to_6d(matmul3(state.base_rot.transpose(-1, -2), reference_base_rot))
        time_left = 1.0 - gamma ** (motion.clip_end_of(frames) - frames).float()
        if hold_last_frame:
            time_left = torch.ones_like(time_left)
        return torch.cat(
            (
                state.heading_invariant_features(),
                motion.joint_pos[frames] - state.joint_pos,
                body_error,
                base_error,
                relative_orientation,
                xi_normalized,
                time_left.unsqueeze(-1),
                goal,
            ),
            -1,
        )
