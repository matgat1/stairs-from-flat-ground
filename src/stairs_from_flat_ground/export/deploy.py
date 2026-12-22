"""Deployment directory of a policy (policy.onnx + env.yaml): the joint section of env.yaml and the ONNX vs torch check.

The deployment code builds the observation from named terms, each with its own history, concatenated term by term
(term-major: [term_1 x H, term_2 x H, ...], oldest first), and feeds it to the ONNX as one flat vector. The action is
mapped to joint targets q = default_joint_pos + action_scale * action, tracked by its PD with the env.yaml gains.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import torch
import yaml

from stairs_from_flat_ground.motion.library import CONTROL_DT
from stairs_from_flat_ground.robots.base import RobotCfg


def split_terms(observation: torch.Tensor, term_sizes: tuple[int, ...], history_length: int) -> list[torch.Tensor]:
    """Flat term-major observation (batch, history_length x sum(term_sizes)) -> one (batch, history_length, size)
    tensor per term, oldest first."""
    batch = observation.shape[0]
    parts = torch.split(observation, [history_length * size for size in term_sizes], -1)
    return [part.reshape(batch, history_length, -1) for part in parts]


def actuator_gains(robot: RobotCfg) -> tuple[list[float], list[float]]:
    """kp, kd of each joint (policy order) of the training actuators."""
    actuators = {name: actuator for actuator in robot.actuators() for name in actuator.target_names_expr}
    return (
        [float(actuators[name].stiffness) for name in robot.joint_names],
        [float(actuators[name].damping) for name in robot.joint_names],
    )


def joints_section(robot: RobotCfg) -> list[dict]:
    """env.yaml ``joints``: the controlled joints (per-joint action scale, gains and default pose of the training), then
    the joints of the deployed robot that the training model welds (R1 wrists: held by PD, not observed)."""
    kp, kd = actuator_gains(robot)
    default_joint_pos, action_scale = robot.default_joint_pos_list, robot.action_scale_list
    controlled = [
        {
            "name": name,
            "action_scale": float(action_scale[joint]),
            "kp": kp[joint],
            "kd": kd[joint],
            "default_joint_pos": float(default_joint_pos[joint]),
            "controlled": True,
        }
        for joint, name in enumerate(robot.joint_names)
    ]
    welded = [
        {
            "name": name,
            "kp": float(joint_kp),
            "kd": float(joint_kd),
            "default_joint_pos": float(position),
            "controlled": False,
        }
        for name, joint_kp, joint_kd, position in robot.deploy_fixed_joints
    ]
    return controlled + welded


def export_onnx(
    module: torch.nn.Module, input_dim: int, out_dir: str, output_names: tuple[str, ...] = ("actions",)
) -> str:
    """policy.onnx of ``module`` (flat observation (1, input_dim) -> actions, then any other outputs: the deployment
    reads the first one)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "policy.onnx")
    torch.onnx.export(
        module,
        (torch.zeros(1, input_dim),),
        path,
        input_names=["obs"],
        output_names=list(output_names),
        opset_version=17,
        dynamo=False,
    )
    return path


def policy_env(
    robot: RobotCfg, history_length: int, terms: tuple[str, ...], source: dict, before: dict, after: dict | None = None
) -> dict:
    """env.yaml of a policy. ``before`` / ``after``: its own sections, before the observation ``terms`` and after them;
    ``source``: provenance (ignored by the deployment)."""
    return {
        "control_dt": CONTROL_DT,
        "history_length": history_length,
        **before,
        "observations": [{"name": term, "scale": 1} for term in terms],
        **(after or {}),
        "joints": joints_section(robot),
        "source": source,
    }


def command_sections(stick_range: Sequence[float], deadzone: float) -> dict:
    """env.yaml sections of the velocity commands: the deployment maps the sticks linearly from [-1, 1] to +-
    ``stick_range`` (vx, vy, wz); commands below ``deadzone`` are zero."""
    axes = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
    return {
        "velocity_deadzone": deadzone,
        "command_ranges": {axis: [-half, half] for axis, half in zip(axes, stick_range, strict=True)},
    }


def random_observations(input_dim: int) -> list[np.ndarray]:
    """Random flat observations for ``check_onnx``."""
    random = np.random.default_rng(0)
    return [random.normal(size=(1, input_dim)).astype(np.float32) * 0.5 for _ in range(8)]


def write_env_yaml(env: dict, out_dir: str):
    with open(os.path.join(out_dir, "env.yaml"), "w") as file:
        yaml.safe_dump(env, file, sort_keys=False)


def check_onnx(module: torch.nn.Module, onnx_path: str, observations: list[np.ndarray]) -> float | None:
    """Largest |ONNX - torch| over the observations (each (1, input_dim)); None without onnxruntime."""
    try:
        import onnxruntime
    except ImportError:
        print("onnxruntime not installed: ONNX vs torch check skipped (uv run --with onnxruntime ...)")
        return None
    session = onnxruntime.InferenceSession(onnx_path)
    difference = 0.0
    for observation in observations:
        onnx_outputs = session.run(None, {"obs": observation})
        with torch.no_grad():
            torch_outputs = module(torch.from_numpy(observation))
        if isinstance(torch_outputs, torch.Tensor):
            torch_outputs = (torch_outputs,)
        for onnx_output, torch_output in zip(onnx_outputs, torch_outputs, strict=True):
            difference = max(difference, float(np.abs(onnx_output - torch_output.numpy()).max()))
    print(f"ONNX vs torch: max |difference| {difference:.2e}")
    return difference


def height_scan_section(height_scan) -> dict:
    """env.yaml description of the ``height_scan`` observation term (``tasks.height_scan.HeightScanCfg``)."""
    num_x, num_y = height_scan.shape
    return {
        "frame": "pelvis position, heading (yaw only) of the pelvis: x forward, y left",
        "value": "terrain height - pelvis height [m], clipped to [-clip, clip]",
        "order": "x-major: k = i * num_y + j, x_i = x_range[0] + i * spacing, y_j = y_range[0] + j * spacing",
        "x_range": list(height_scan.x_range),
        "y_range": list(height_scan.y_range),
        "spacing": height_scan.spacing,
        "shape": [num_x, num_y],
        "clip": height_scan.clip,
    }
