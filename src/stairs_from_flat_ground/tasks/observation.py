"""Proprioceptive observation of the policy, shared by the tracking and the velocity tasks (paper Table A.1).

Layout of an observation (..., dim(num_joints)):
    joint positions relative to the default pose, as read by the encoders (num_joints)
    joint velocities (num_joints)
    base angular velocity in the base frame (3)
    gravity direction in the base frame (3)
    previous action (num_joints)
    reference base orientation relative to the base, 6D (6): identity for the velocity task (no reference)
"""

from __future__ import annotations

import torch

from stairs_from_flat_ground.core.rotations import mat_to_6d, matmul3, matvec3
from stairs_from_flat_ground.core.sim_context import SimContextLayout
from stairs_from_flat_ground.core.state import State

IDENTITY_6D = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
"""6D representation of the identity rotation."""


class ProprioceptiveObservation:
    def __init__(
        self,
        default_joint_pos: torch.Tensor,
        sim_context_layout: SimContextLayout,
        joint_vel_noise: float,
        joint_pos_noise: float = 0.01,
        ang_vel_noise: float = 0.2,
        gravity_noise: float = 0.05,
        reference_orientation_noise: float = 0.05,
    ):
        """``default_joint_pos`` (num_joints,); noises: half-widths of the uniform observation noise (paper Table A.1,
        except the joint velocity: per robot)."""
        num_joints = default_joint_pos.shape[0]
        device = default_joint_pos.device
        self.default_joint_pos = default_joint_pos
        self.sim_context_layout = sim_context_layout
        self.dim = self.observation_dim(num_joints)
        self.noise = torch.cat(
            (
                torch.full((num_joints,), joint_pos_noise),
                torch.full((num_joints,), joint_vel_noise),
                torch.full((3,), ang_vel_noise),
                torch.full((3,), gravity_noise),
                torch.zeros(num_joints),
                torch.full((6,), reference_orientation_noise),
            )
        ).to(device)
        """(dim,) half-width of the uniform noise of each entry."""
        # Made once: a host-to-device copy per call would break CUDA-graph capture
        self.identity_6d = torch.tensor(IDENTITY_6D, device=device)

    @staticmethod
    def observation_dim(num_joints: int) -> int:
        return num_joints + num_joints + 3 + 3 + num_joints + 6

    def compute(
        self, state: State, previous_action: torch.Tensor, xi: torch.Tensor, reference_base_rot: torch.Tensor | None
    ) -> torch.Tensor:
        """Noise-free observation. ``reference_base_rot`` (..., 3, 3): the reference base orientation of the tracking
        task; None for the velocity task (the identity is observed instead)."""
        base_rot_transposed = state.base_rot.transpose(-1, -2)
        encoder_offset = self.sim_context_layout.get(xi, "joint_offset")
        gravity_in_base = -state.base_rot[..., 2, :]  # R^T (0, 0, -1)
        if reference_base_rot is None:
            relative_orientation = self.identity_6d.expand(state.joint_pos.shape[:-1] + (6,))
        else:
            relative_orientation = mat_to_6d(matmul3(base_rot_transposed, reference_base_rot))
        return torch.cat(
            (
                state.joint_pos - self.default_joint_pos - encoder_offset,
                state.joint_vel,
                matvec3(base_rot_transposed, state.base_ang_vel),
                gravity_in_base,
                previous_action,
                relative_orientation,
            ),
            -1,
        )

    def without_reference(self, observation: torch.Tensor, no_reference: torch.Tensor) -> torch.Tensor:
        """``observation`` with the reference orientation replaced by the identity where ``no_reference`` (...,) is
        true (velocity worlds of a simulator that also runs tracking worlds)."""
        identity = self.identity_6d.expand(observation.shape[:-1] + (6,))
        return torch.where(no_reference.unsqueeze(-1), torch.cat((observation[..., :-6], identity), -1), observation)

    def add_noise(self, observation: torch.Tensor) -> torch.Tensor:
        """Uniform noise of half-width ``noise`` on each entry."""
        return observation + (2 * torch.rand_like(observation) - 1) * self.noise
