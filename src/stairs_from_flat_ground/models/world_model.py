"""Deterministic world model s_{t+1} = f(s_t, a_t, [a_{t-1}], xi, [scan_t]) (SuperMimic paper §3.2, Table A.4).

On a terrain (``scan_dim`` > 0) the model also sees the exact height scan around the base (in place of the base z,
``State.heading_invariant_features``): the terrain the robot is about to touch.

The network predicts frame-local increments from heading-invariant inputs, integrated semi-implicitly (BlinkMimic's
structured world model): positions follow the predicted velocities, and the network predicts the velocity increments
plus small position corrections on top of that drift.

Increment layout (..., increment_dim(num_joints)): base position in the heading frame (3), base rotation vector in the
base frame (3), base linear and angular velocities in the base frame (3 + 3), joint positions, joint velocities.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stairs_from_flat_ground.core.rotations import matmul3, matvec3, so3_exp, so3_log, yaw_mat
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.models.layers import RunningNormalizer, mlp, run_mlp

DRIFT_WEIGHT = 0.625
"""Weight of the new velocity in the position drift: n semi-implicit substeps with a linearly changing velocity give
sum_k k / n / n = (n + 1) / (2 n); n = 4 substeps -> 0.625 (residual std of the joint-position increment: 16 % with 0.5,
11 % with 0.625, 17 % with 1.0)."""


def increment_dim(num_joints: int) -> int:
    return 3 + 3 + 3 + 3 + num_joints + num_joints


def state_difference(state: State, next_state: State) -> torch.Tensor:
    """(..., increment_dim) frame-local difference from ``state`` to ``next_state`` (frames of ``state``)."""
    heading_transposed = yaw_mat(state.base_rot).transpose(-1, -2)
    base_rot_transposed = state.base_rot.transpose(-1, -2)
    return torch.cat(
        (
            matvec3(heading_transposed, next_state.base_pos - state.base_pos),
            so3_log(matmul3(base_rot_transposed, next_state.base_rot)),
            matvec3(base_rot_transposed, next_state.base_lin_vel - state.base_lin_vel),
            matvec3(base_rot_transposed, next_state.base_ang_vel - state.base_ang_vel),
            next_state.joint_pos - state.joint_pos,
            next_state.joint_vel - state.joint_vel,
        ),
        -1,
    )


class WorldModel(nn.Module):
    def __init__(
        self,
        num_joints: int,
        sim_context_dim: int,
        use_previous_action: bool,
        hidden: tuple[int, ...] = (1024, 1024, 1024),
        control_dt: float = 0.02,
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        scan_dim: int = 0,
    ):
        """``use_previous_action``: the model also sees a_{t-1} (with a command delay, the actuators still track the
        previous target during the first physics steps of a control step). ``scan_dim``: size of the height scan
        input (0: flat ground, no scan)."""
        super().__init__()
        self.num_joints = num_joints
        self.use_previous_action = use_previous_action
        self.control_dt = control_dt
        self.autocast_dtype = autocast_dtype
        self.scan_dim = scan_dim
        self.input_dim = State.heading_invariant_dim(num_joints, scan_dim) + num_joints * (
            2 if use_previous_action else 1
        )
        self.input_dim += sim_context_dim
        self.output_dim = increment_dim(num_joints)
        self.network = mlp(self.input_dim, hidden, self.output_dim, activation=nn.SiLU, layer_norm=True)
        # Zero output at start: the first predictions are the drift alone
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.input_normalizer = RunningNormalizer(self.input_dim)
        self.output_normalizer = RunningNormalizer(self.output_dim, epsilon=1e-4)
        """Statistics of the network targets (velocity increments and position corrections)."""
        self.increment_normalizer = RunningNormalizer(self.output_dim, epsilon=1e-4)
        """Statistics of the plain increments (state_difference): the scale of the training loss."""

    # ------------------------------------------------------------------ network inputs and targets
    def inputs(
        self,
        state: State,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        xi_normalized: torch.Tensor,
        scan: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert (scan is not None) == (self.scan_dim > 0), "the scan is given exactly when the model has a scan input"
        features = state.heading_invariant_features(scan)
        if self.use_previous_action:
            return torch.cat((features, action, previous_action, xi_normalized), -1)
        return torch.cat((features, action, xi_normalized), -1)

    def _drift(
        self, state: State, next_lin_vel: torch.Tensor, next_ang_vel: torch.Tensor, next_joint_vel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Semi-implicit position update implied by the old and new velocities, in the frames of the increments:
        heading frame for the base position, base frame for the rotation vector."""
        old_weight = self.control_dt * (1 - DRIFT_WEIGHT)
        new_weight = self.control_dt * DRIFT_WEIGHT
        heading_transposed = yaw_mat(state.base_rot).transpose(-1, -2)
        base_rot_transposed = state.base_rot.transpose(-1, -2)
        return (
            matvec3(heading_transposed, old_weight * state.base_lin_vel + new_weight * next_lin_vel),
            matvec3(base_rot_transposed, old_weight * state.base_ang_vel + new_weight * next_ang_vel),
            old_weight * state.joint_vel + new_weight * next_joint_vel,
        )

    def targets(self, state: State, next_state: State) -> torch.Tensor:
        """Regression targets of the network: the velocity increments and the position corrections beyond the drift."""
        num_joints = self.num_joints
        increments = state_difference(state, next_state)
        base_pos, base_rotvec, base_lin_vel, base_ang_vel, joint_pos, joint_vel = increments.split(
            (3, 3, 3, 3, num_joints, num_joints), -1
        )
        drift_pos, drift_rotvec, drift_joint_pos = self._drift(
            state, next_state.base_lin_vel, next_state.base_ang_vel, next_state.joint_vel
        )
        return torch.cat(
            (
                base_pos - drift_pos,
                base_rotvec - drift_rotvec,
                base_lin_vel,
                base_ang_vel,
                joint_pos - drift_joint_pos,
                joint_vel,
            ),
            -1,
        )

    # ------------------------------------------------------------------ prediction
    def step(
        self,
        state: State,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        xi_normalized: torch.Tensor,
        scan: torch.Tensor | None = None,
    ) -> State:
        """Predicted next state (``scan``: the exact height scan of ``state``, with a scan input)."""
        normalized_output = run_mlp(
            self.network,
            self.input_normalizer(self.inputs(state, action, previous_action, xi_normalized, scan)),
            self.autocast_dtype,
        )
        output = normalized_output * self.output_normalizer.std() + self.output_normalizer.mean
        return self.integrate(state, output)

    def integrate(self, state: State, output: torch.Tensor) -> State:
        """Next state from the denormalized network output (the layout of ``targets``)."""
        num_joints = self.num_joints
        base_pos, base_rotvec, base_lin_vel, base_ang_vel, joint_pos, joint_vel = output.split(
            (3, 3, 3, 3, num_joints, num_joints), -1
        )
        # Velocities first (base-frame increments rotated to the world frame), then positions with the drift
        next_lin_vel = state.base_lin_vel + matvec3(state.base_rot, base_lin_vel)
        next_ang_vel = state.base_ang_vel + matvec3(state.base_rot, base_ang_vel)
        next_joint_vel = state.joint_vel + joint_vel
        drift_pos, drift_rotvec, drift_joint_pos = self._drift(state, next_lin_vel, next_ang_vel, next_joint_vel)
        heading = yaw_mat(state.base_rot)
        return State(
            base_pos=state.base_pos + matvec3(heading, base_pos + drift_pos),
            base_rot=matmul3(state.base_rot, so3_exp(base_rotvec + drift_rotvec)),
            base_lin_vel=next_lin_vel,
            base_ang_vel=next_ang_vel,
            joint_pos=state.joint_pos + (joint_pos + drift_joint_pos),
            joint_vel=next_joint_vel,
        )
