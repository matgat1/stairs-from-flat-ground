"""Synthetic reference clips for the tests (the training motions are not distributed): standing, hopping in place
(frames in flight), and a stepping gait walking forward, backward and turning. The motions are rough (no balance, feet
sliding a little) but have the format, frame rate and joint order of the real clips, which is all the tests need."""

from __future__ import annotations

import os

import numpy as np

from stairs_from_flat_ground.robots.base import RobotCfg, match_joint_values

DURATION = 4.0
"""Length of each clip [s]."""
STEP_FREQUENCY = 1.0
"""Gait cycles per second."""


START_XY = (1.0, 0.5)
"""Base position of the first frame [m] (away from the origin)."""


def _clip(
    robot: RobotCfg, forward_speed: float, yaw_rate: float, stepping: bool, hop_height: float = 0.0
) -> np.ndarray:
    """(num_frames, 7 + num_joints) CSV rows: base position, base quaternion xyzw, joint angles."""
    times = np.arange(int(DURATION * robot.motion_fps)) / robot.motion_fps
    joint_pos = np.tile(match_joint_values(robot.default_joint_pos, robot.joint_names, 0.0), (len(times), 1))
    if stepping:
        phase = 2 * np.pi * STEP_FREQUENCY * times
        for side, sign in (("left", 1.0), ("right", -1.0)):
            swing = sign * np.sin(phase)
            index = robot.joint_names.index
            joint_pos[:, index(f"{side}_hip_pitch_joint")] += -0.3 * swing
            joint_pos[:, index(f"{side}_knee_joint")] += 0.5 * np.maximum(swing, 0.0)
            joint_pos[:, index(f"{side}_shoulder_pitch_joint")] += 0.2 * swing
    yaw = yaw_rate * times
    heading = np.stack((np.cos(yaw), np.sin(yaw)), -1)
    base_xy = np.array(START_XY) + np.cumsum(forward_speed * heading / robot.motion_fps, 0)
    hop = hop_height * np.maximum(np.sin(2 * np.pi * STEP_FREQUENCY * times), 0.0)
    base_z = (robot.init_height + hop)[:, None]
    quat_xyzw = np.stack((np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2), np.cos(yaw / 2)), -1)
    return np.concatenate((base_xy, base_z, quat_xyzw, joint_pos), -1)


CLIPS = {
    "stand": dict(forward_speed=0.0, yaw_rate=0.0, stepping=False),
    "hop": dict(forward_speed=0.0, yaw_rate=0.0, stepping=False, hop_height=0.15),
    "walk_forward": dict(forward_speed=0.5, yaw_rate=0.0, stepping=True),
    "walk_backward": dict(forward_speed=-0.3, yaw_rate=0.0, stepping=True),
    "turn_left": dict(forward_speed=0.2, yaw_rate=0.5, stepping=True),
}


def write_synthetic_motions(robot: RobotCfg, directory: str) -> str:
    """Write the CLIPS as ``<name>.csv`` in ``directory``; returns it."""
    os.makedirs(directory, exist_ok=True)
    for name, settings in CLIPS.items():
        np.savetxt(os.path.join(directory, f"{name}.csv"), _clip(robot, **settings), delimiter=",", fmt="%.6f")
    return directory
