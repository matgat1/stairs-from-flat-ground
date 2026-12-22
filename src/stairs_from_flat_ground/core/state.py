"""State of the robot, shared by the simulator, the tasks, the world model and the replay buffer.

The "base" is the floating base of the robot: the body attached to the world by the free joint (the pelvis of the R1).
Its pose and velocity plus the joint angles and velocities define the whole robot; every other body follows from them by
forward kinematics.

A ``State`` holds tensors with any leading batch shape (``...``): (num_envs,) in the simulator, (batch, horizon) in
the world-model rollouts. It is a plain dataclass, which torch.compile (fullgraph) and CUDA-graph capture accept as
input and output.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from stairs_from_flat_ground.core.rotations import mat_to_6d, mat_to_quat, matmul3, matvec3, quat_to_mat, yaw_mat

FIELDS = ("base_pos", "base_rot", "base_lin_vel", "base_ang_vel", "joint_pos", "joint_vel")
"""Fields of ``State``, in its order."""


@dataclass
class State:
    base_pos: torch.Tensor
    """(..., 3) base body origin in the world frame [m]."""
    base_rot: torch.Tensor
    """(..., 3, 3) base body orientation: maps base-frame vectors to the world frame."""
    base_lin_vel: torch.Tensor
    """(..., 3) linear velocity of the base body origin, world frame [m/s]."""
    base_ang_vel: torch.Tensor
    """(..., 3) angular velocity of the base body, world frame [rad/s]."""
    joint_pos: torch.Tensor
    """(..., num_joints) joint positions in the robot's joint order [rad]."""
    joint_vel: torch.Tensor
    """(..., num_joints) joint velocities [rad/s]."""

    @property
    def num_joints(self) -> int:
        return self.joint_pos.shape[-1]

    # ------------------------------------------------------------------ flat layout (replay buffer)
    def flatten(self) -> torch.Tensor:
        """(..., flat_dim(num_joints)): base position (3), base quaternion wxyz (4), base linear velocity (3), base
        angular velocity (3), joint positions, joint velocities."""
        return torch.cat(
            (
                self.base_pos,
                mat_to_quat(self.base_rot),
                self.base_lin_vel,
                self.base_ang_vel,
                self.joint_pos,
                self.joint_vel,
            ),
            -1,
        )

    @staticmethod
    def flat_dim(num_joints: int) -> int:
        return 3 + 4 + 3 + 3 + num_joints + num_joints

    @classmethod
    def from_flat(cls, flat: torch.Tensor) -> State:
        """Inverse of ``flatten`` (views of ``flat``, except the rotation matrix)."""
        num_joints = (flat.shape[-1] - 13) // 2
        return cls(
            base_pos=flat[..., 0:3],
            base_rot=quat_to_mat(flat[..., 3:7]),
            base_lin_vel=flat[..., 7:10],
            base_ang_vel=flat[..., 10:13],
            joint_pos=flat[..., 13 : 13 + num_joints],
            joint_vel=flat[..., 13 + num_joints :],
        )

    @classmethod
    def stack(cls, states: list[State], dim: int) -> State:
        """Stack every field of ``states`` along a new dimension ``dim`` (counted on the batch dimensions)."""

        def stack_field(name: str) -> torch.Tensor:
            field_dims = 2 if name == "base_rot" else 1
            return torch.stack([getattr(state, name) for state in states], dim if dim >= 0 else dim - field_dims)

        return cls(*[stack_field(name) for name in FIELDS])

    def map(self, function: Callable[[torch.Tensor], torch.Tensor]) -> State:
        """``function`` applied to every field."""
        return State(*[function(getattr(self, name)) for name in FIELDS])

    def detach(self) -> State:
        return self.map(lambda field: field.detach())

    def select(self, index) -> State:
        """The rows ``index`` (any tensor index on the first batch dimension) of every field."""
        return self.map(lambda field: field[index])

    def merge_leading_dims(self) -> State:
        """The first two batch dimensions merged into one: (horizon, batch, ...) -> (horizon x batch, ...)."""
        return self.map(lambda field: field.flatten(0, 1))

    # ------------------------------------------------------------------ features
    def heading_invariant_features(self, scan: torch.Tensor | None = None) -> torch.Tensor:
        """(..., heading_invariant_dim(num_joints)) features invariant to the horizontal position and the heading:
        base height (1), base tilt relative to its heading as 6D (6), base linear and angular velocities in the base
        frame (3 + 3), joint positions and velocities.

        On a terrain, ``scan`` (..., scan_dim): the height scan (terrain height minus base height around the base,
        ``tasks/height_scan.py``) replaces the base height, which is relative to the spawn point and meaningless on
        stairs (the scan holds the base height above the terrain); it comes last."""
        heading = yaw_mat(self.base_rot)
        base_rot_transposed = self.base_rot.transpose(-1, -2)
        features = [
            mat_to_6d(matmul3(heading.transpose(-1, -2), self.base_rot)),
            matvec3(base_rot_transposed, self.base_lin_vel),
            matvec3(base_rot_transposed, self.base_ang_vel),
            self.joint_pos,
            self.joint_vel,
        ]
        if scan is None:
            return torch.cat([self.base_pos[..., 2:3]] + features, -1)
        return torch.cat(features + [scan], -1)

    @staticmethod
    def heading_invariant_dim(num_joints: int, scan_dim: int = 0) -> int:
        """Size of ``heading_invariant_features`` (``scan_dim``: with a height scan of that size)."""
        base_height_dim = 1 if scan_dim == 0 else scan_dim
        return base_height_dim + 6 + 3 + 3 + num_joints + num_joints
