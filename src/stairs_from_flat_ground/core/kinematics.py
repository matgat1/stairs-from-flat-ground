"""Differentiable forward kinematics of the robot in torch, built from its MJCF.

The same forward kinematics computes the tracked-body poses and velocities of the reference motion, of the simulator
states and of the world-model predictions, so the analytic reward of imagined transitions matches the reward the
simulator transitions are labeled with.
"""

from __future__ import annotations

from typing import NamedTuple

import mujoco
import numpy as np
import torch

from stairs_from_flat_ground.core.rotations import axis_angle_to_mat, matmul3, matvec3, quat_to_mat
from stairs_from_flat_ground.core.state import State

FREE_BASE = -1
"""``joint_index`` of the base body (free joint)."""
WELDED = -2
"""``joint_index`` of a body welded to its parent (e.g. the R1's wrist_roll_link, a tracked hand without a joint)."""


class BodyStates(NamedTuple):
    """Poses and velocities of a set of bodies, world frame."""

    pos: torch.Tensor
    """(..., num_bodies, 3) body origins [m]."""
    rot: torch.Tensor
    """(..., num_bodies, 3, 3) body orientations."""
    lin_vel: torch.Tensor
    """(..., num_bodies, 3) linear velocities of the body origins [m/s]."""
    ang_vel: torch.Tensor
    """(..., num_bodies, 3) angular velocities [rad/s]."""


class Kinematics:
    """Forward kinematics of a tree of hinge joints under a free base body.

    Every body of the MJCF that moves with the robot is kept, in MuJoCo's tree order (parents before children).
    """

    def __init__(self, mjcf_path: str, joint_names: tuple[str, ...], tracked_bodies: tuple[str, ...], device: str):
        model = mujoco.MjModel.from_xml_path(mjcf_path)
        joint_index_of_name = {name: index for index, name in enumerate(joint_names)}
        body_names, parent_index, joint_index, axes, offset_pos, offset_quat = [], [], [], [], [], []
        local_index_of_mujoco_body = {}
        for mujoco_body in range(1, model.nbody):
            name = model.body(mujoco_body).name
            mujoco_parent = model.body_parentid[mujoco_body]
            if model.body_jntnum[mujoco_body] == 0:
                if mujoco_parent not in local_index_of_mujoco_body:
                    continue  # static body attached to the world (not part of the robot)
                local_index_of_mujoco_body[mujoco_body] = len(body_names)
                body_names.append(name)
                parent_index.append(local_index_of_mujoco_body[mujoco_parent])
                joint_index.append(WELDED)
                axes.append(np.zeros(3))
            else:
                assert model.body_jntnum[mujoco_body] == 1, f"{name}: more than one joint per body is not supported"
                joint = model.body_jntadr[mujoco_body]
                local_index_of_mujoco_body[mujoco_body] = len(body_names)
                body_names.append(name)
                if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                    parent_index.append(-1)
                    joint_index.append(FREE_BASE)
                else:
                    assert model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE, f"{name}: only hinge joints"
                    assert not model.jnt_pos[joint].any(), f"{name}: the joint must sit at the body origin"
                    parent_index.append(local_index_of_mujoco_body[mujoco_parent])
                    joint_index.append(joint_index_of_name[model.joint(joint).name])
                axes.append(model.jnt_axis[joint].copy())
            offset_pos.append(model.body_pos[mujoco_body].copy())
            offset_quat.append(model.body_quat[mujoco_body].copy())

        self.device = device
        self.body_names: list[str] = body_names
        self.num_bodies = len(body_names)
        self.parent_index: list[int] = parent_index
        """Local index of each body's parent, -1 for the base."""
        self.joint_index: list[int] = joint_index
        """Index in ``joint_names`` of each body's joint, or FREE_BASE / WELDED."""
        self.joint_axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        """(num_bodies, 3) hinge axis of each body's joint, in the body frame."""
        self.offset_pos = torch.tensor(np.array(offset_pos), dtype=torch.float32, device=device)
        """(num_bodies, 3) body origin in its parent's frame."""
        self.offset_rot = quat_to_mat(torch.tensor(np.array(offset_quat), dtype=torch.float32, device=device))
        """(num_bodies, 3, 3) body orientation in its parent's frame at zero joint angle."""
        self.tracked_index: list[int] = [body_names.index(name) for name in tracked_bodies]
        """Local indices of the tracked bodies (the first one is the base)."""

        # Joint limits in joint_names order
        lower, upper = np.zeros(len(joint_names)), np.zeros(len(joint_names))
        for joint in range(model.njnt):
            name = model.joint(joint).name
            if name in joint_index_of_name:
                lower[joint_index_of_name[name]], upper[joint_index_of_name[name]] = model.jnt_range[joint]
        self.joint_pos_lower = torch.tensor(lower, dtype=torch.float32, device=device)
        """(num_joints,) lower joint limits [rad]."""
        self.joint_pos_upper = torch.tensor(upper, dtype=torch.float32, device=device)
        """(num_joints,) upper joint limits [rad]."""

    def forward(self, state: State, all_bodies: bool = False) -> BodyStates:
        """World poses and velocities of the tracked bodies (``all_bodies``: of every body, in ``body_names`` order)."""
        pos, rot = [None] * self.num_bodies, [None] * self.num_bodies
        lin_vel, ang_vel = [None] * self.num_bodies, [None] * self.num_bodies
        for body in range(self.num_bodies):
            parent = self.parent_index[body]
            if parent < 0:
                pos[body], rot[body] = state.base_pos, state.base_rot
                lin_vel[body], ang_vel[body] = state.base_lin_vel, state.base_ang_vel
                continue
            joint = self.joint_index[body]
            parent_rot = rot[parent]
            body_pos = pos[parent] + matvec3(parent_rot, self.offset_pos[body])
            rot_at_zero_angle = matmul3(parent_rot, self.offset_rot[body])
            if joint == WELDED:
                body_rot, body_ang_vel = rot_at_zero_angle, ang_vel[parent]
            else:
                body_rot = matmul3(
                    rot_at_zero_angle, axis_angle_to_mat(self.joint_axes[body], state.joint_pos[..., joint])
                )
                axis_world = matvec3(rot_at_zero_angle, self.joint_axes[body])
                body_ang_vel = ang_vel[parent] + axis_world * state.joint_vel[..., joint : joint + 1]
            body_lin_vel = lin_vel[parent] + torch.cross(ang_vel[parent], body_pos - pos[parent], dim=-1)
            pos[body], rot[body], lin_vel[body], ang_vel[body] = body_pos, body_rot, body_lin_vel, body_ang_vel
        selected = range(self.num_bodies) if all_bodies else self.tracked_index
        return BodyStates(
            pos=torch.stack([pos[body] for body in selected], -2),
            rot=torch.stack([rot[body] for body in selected], -3),
            lin_vel=torch.stack([lin_vel[body] for body in selected], -2),
            ang_vel=torch.stack([ang_vel[body] for body in selected], -2),
        )
