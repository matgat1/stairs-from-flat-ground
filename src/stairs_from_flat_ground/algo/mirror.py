"""Left-right mirror of states, actions and sim context: data augmentation of the world model.

The mirror is the reflection M = diag(1, -1, 1) of the world y axis: positions and linear velocities map to M x,
rotations to M R M, angular velocities (pseudo-vectors) to -M w, and joints to their left / right partner
(``RobotCfg.mirror_partner``), with the sign flipped for roll and yaw joints (and the robot's ``mirror_flip_joints``).
The reflection is applied as sign flips (exact).
"""

from __future__ import annotations

import torch

from stairs_from_flat_ground.core.sim_context import SimContextLayout
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.robots.base import RobotCfg

PER_JOINT_CONTEXT = ("kp", "kd", "frictionloss", "frictionloss_add", "damping_add")
"""Sim-context entries per joint with a sign-free magnitude: the mirror swaps left and right."""
SYMMETRIC_CONTEXT = ("com_mass_add", "delay")
"""Scalar sim-context entries the mirror leaves unchanged."""


class Mirror:
    def __init__(self, robot: RobotCfg, layout: SimContextLayout, device: str):
        names = list(robot.joint_names)
        partner, sign = [], []
        for name in names:
            partner.append(names.index(robot.mirror_partner(name)))
            flips = any(f"_{axis}_" in name for axis in ("roll", "yaw")) or name in robot.mirror_flip_joints
            sign.append(-1.0 if flips else 1.0)
        self.joint_partner = torch.tensor(partner, device=device)
        self.joint_sign = torch.tensor(sign, device=device)
        self.vector_sign = torch.tensor([1.0, -1.0, 1.0], device=device)
        """M = diag(vector_sign)."""
        self.matrix_sign = self.vector_sign.unsqueeze(-1) * self.vector_sign
        """(M R M)_ij = m_i R_ij m_j."""
        self.layout = layout
        unknown = (
            set(layout.slices) - {"friction", "joint_offset", "com"} - set(PER_JOINT_CONTEXT) - set(SYMMETRIC_CONTEXT)
        )
        assert not unknown, f"mirror of the sim-context entries {unknown} is not defined"

    def joints(self, values: torch.Tensor) -> torch.Tensor:
        """Mirror of per-joint values (..., num_joints): actions, joint positions and velocities."""
        return values[..., self.joint_partner] * self.joint_sign

    def state(self, state: State) -> State:
        return State(
            base_pos=state.base_pos * self.vector_sign,
            base_rot=state.base_rot * self.matrix_sign,
            base_lin_vel=state.base_lin_vel * self.vector_sign,
            base_ang_vel=-(state.base_ang_vel * self.vector_sign),
            joint_pos=self.joints(state.joint_pos),
            joint_vel=self.joints(state.joint_vel),
        )

    def flat_state(self, flat_state: torch.Tensor) -> torch.Tensor:
        return self.state(State.from_flat(flat_state)).flatten()

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        mirrored = xi.clone()
        joint_offset = self.layout.slices["joint_offset"]
        mirrored[..., joint_offset] = self.joints(xi[..., joint_offset])
        lateral_com = self.layout.slices["com"].start + 1
        mirrored[..., lateral_com] = -xi[..., lateral_com]
        for name in PER_JOINT_CONTEXT:
            if name in self.layout.slices:
                entries = self.layout.slices[name]
                mirrored[..., entries] = xi[..., entries][..., self.joint_partner]
        return mirrored
