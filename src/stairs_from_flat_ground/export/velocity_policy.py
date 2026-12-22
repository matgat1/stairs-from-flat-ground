"""Velocity controller of a velocity-task run, as a deployment directory (policy.onnx + env.yaml).

Observation terms (env.yaml order), history H at 50 Hz:
    joint_pos_rel (J)      q - default_joint_pos          joint_vel_rel (J)        qd
    base_ang_vel (3)       pelvis angular velocity, pelvis frame (IMU gyroscope)
    projected_gravity (3)  gravity direction in the pelvis frame
    last_action (J)        previous policy output         generated_commands (3)   (vx, vy, wz); the last frame is used
    height_scan (S)        only for a ``--use-terrain`` run: terrain height minus pelvis height at the scan points
                           (``tasks.height_scan``, described in env.yaml); the last frame is used
The ONNX rearranges them into the training observation (time-major, identity reference orientation) before the velocity
encoder and the decoder.
"""

from __future__ import annotations

import os

import torch
from torch import nn

from stairs_from_flat_ground.export.deploy import (
    check_onnx,
    command_sections,
    export_onnx,
    height_scan_section,
    policy_env,
    random_observations,
    split_terms,
    write_env_yaml,
)
from stairs_from_flat_ground.models.policy import Policy
from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.tasks.height_scan import HeightScanCfg
from stairs_from_flat_ground.tasks.observation import IDENTITY_6D
from stairs_from_flat_ground.tasks.velocity import VelocityTaskCfg

TERMS = ("joint_pos_rel", "joint_vel_rel", "base_ang_vel", "projected_gravity", "last_action", "generated_commands")


def term_sizes(num_joints: int, scan_dim: int = 0) -> tuple[int, ...]:
    return (num_joints, num_joints, 3, 3, num_joints, 3) + ((scan_dim,) if scan_dim else ())


class DeployVelocityPolicy(nn.Module):
    """Flat deployment observation (batch, H x sum(term sizes)), term-major -> action (batch, num_joints)."""

    def __init__(self, policy: Policy, num_joints: int):
        super().__init__()
        self.policy = policy
        self.sizes = term_sizes(num_joints, policy.scan_dim)
        self.register_buffer("identity_6d", torch.tensor(IDENTITY_6D))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        history_length = self.policy.history_length
        terms = split_terms(observation, self.sizes, history_length)
        joint_pos, joint_vel, ang_vel, gravity, last_action, command = terms[:6]
        scan = terms[6][:, -1] if self.policy.scan_dim else None
        no_reference = self.identity_6d.expand(observation.shape[0], history_length, 6)
        # The training observation layout (tasks/observation.py)
        history = torch.cat((joint_pos, joint_vel, ang_vel, gravity, last_action, no_reference), -1)
        action, _ = self.policy.forward_velocity(history, command[:, -1], scan=scan)
        return action


def export_velocity_policy(
    policy: Policy,
    robot: RobotCfg,
    velocity_cfg: VelocityTaskCfg,
    out_dir: str,
    stick_range: tuple[float | None, float | None, float | None] = (None, None, None),
    deadzone: float = 0.1,
    source: dict | None = None,
    height_scan: HeightScanCfg | None = None,
):
    """``stick_range``: half-ranges of the sticks (vx, vy, wz); the deployment maps each stick linearly from [-1, 1] to
    [-range, range], so symmetric ranges keep the released stick at zero. None: the smaller magnitude of the training
    range. ``deadzone``: commands below it are zero (the policy does not track |v| < ~0.2 m/s). ``height_scan``: the
    run's scan (``--use-terrain`` runs, whose velocity encoder reads it)."""
    assert (height_scan is not None) == (policy.scan_dim > 0), "the scan settings are given exactly for a scan policy"
    module = DeployVelocityPolicy(policy, robot.num_joints).eval()
    input_dim = policy.history_length * sum(module.sizes)
    onnx_path = export_onnx(module, input_dim, out_dir)
    half_range = [
        float(value) if value is not None else float(min(abs(low), abs(high)))
        for value, (low, high) in zip(stick_range, velocity_cfg.command_range, strict=True)
    ]
    source = {
        **(source or {}),
        "robot": robot.name,
        "training_ranges": {
            axis: list(axis_range)
            for axis, axis_range in zip(("vx", "vy", "wz"), velocity_cfg.command_range, strict=True)
        },
        "reset_keyframe": "balanced_standing (the training default pose)",
    }
    terms, scan_sections = TERMS, {}
    if height_scan:
        terms, scan_sections = (*TERMS, "height_scan"), {"height_scan": height_scan_section(height_scan)}
    commands = command_sections(half_range, deadzone)
    write_env_yaml(policy_env(robot, policy.history_length, terms, source, commands, scan_sections), out_dir)
    check_onnx(module, onnx_path, random_observations(input_dim))
    print(
        f"wrote {os.path.join(out_dir, 'policy.onnx')} (input (1, {input_dim}), output (1, {robot.num_joints})) and "
        f"env.yaml | scan {height_scan.shape if height_scan else None} | sticks vx +-{half_range[0]} "
        f"vy +-{half_range[1]} wz +-{half_range[2]}, deadzone {deadzone}"
    )
