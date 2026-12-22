"""Shared fixtures of the behavior tests: a robot with its kinematics, reference motions and tasks."""

from __future__ import annotations

import dataclasses
import tempfile
from dataclasses import dataclass

import pytest
import torch
from synthetic_motions import write_synthetic_motions

from stairs_from_flat_ground.core import rotations
from stairs_from_flat_ground.core.kinematics import Kinematics
from stairs_from_flat_ground.core.sim_context import SimContextLayout
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.motion.library import MotionLibrary
from stairs_from_flat_ground.robots import make_robot
from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.tasks.observation import ProprioceptiveObservation
from stairs_from_flat_ground.tasks.tracking import TrackingTask

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@dataclass
class Setup:
    robot: RobotCfg
    kinematics: Kinematics
    motion: MotionLibrary
    layout: SimContextLayout
    observation: ProprioceptiveObservation

    def tracking(self, **kwargs) -> TrackingTask:
        """Tracking task with 10 goal frames; ``kwargs``: TrackingTask options."""
        return TrackingTask(self.robot, self.motion, self.kinematics, self.observation, 10, **kwargs)


SYNTHETIC_MOTION_DIR = tempfile.mkdtemp(prefix="synthetic_motions_")
"""Clips of the tests (tests/synthetic_motions.py), written once per session."""


def make_test_robot(name: str = "r1", **overrides) -> RobotCfg:
    """The robot ``name`` with the synthetic clips as its motion directory."""
    robot = make_robot(name, **overrides)
    write_synthetic_motions(robot, SYNTHETIC_MOTION_DIR)
    return dataclasses.replace(robot, motion_dir=SYNTHETIC_MOTION_DIR)


def build_setup(name: str) -> Setup:
    robot = make_test_robot(name)
    kinematics = Kinematics(robot.mjcf_path, robot.joint_names, robot.tracked_bodies, DEVICE)
    motion = MotionLibrary(robot, kinematics, robot.motion_dir, DEVICE)
    layout = SimContextLayout(robot.domain_randomization, robot.num_joints, DEVICE)
    observation = ProprioceptiveObservation(
        torch.tensor(robot.default_joint_pos_list, device=DEVICE), layout, robot.joint_vel_noise
    )
    return Setup(robot, kinematics, motion, layout, observation)


@pytest.fixture(scope="session")
def r1() -> Setup:
    return build_setup("r1")


def random_rotations(n: int) -> torch.Tensor:
    return rotations.quat_to_mat(torch.randn(n, 4, device=DEVICE))


def random_state(n: int, num_joints: int) -> State:
    return State(
        base_pos=torch.randn(n, 3, device=DEVICE),
        base_rot=random_rotations(n),
        base_lin_vel=torch.randn(n, 3, device=DEVICE),
        base_ang_vel=torch.randn(n, 3, device=DEVICE),
        joint_pos=torch.randn(n, num_joints, device=DEVICE),
        joint_vel=torch.randn(n, num_joints, device=DEVICE),
    )


def yaw_rotation(angle: torch.Tensor) -> torch.Tensor:
    """(n, 3, 3) rotations about the world z axis."""
    cos, sin, zero, one = angle.cos(), angle.sin(), torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack((cos, -sin, zero, sin, cos, zero, zero, zero, one), -1).view(-1, 3, 3)


def turned_about_z(state: State, rotation: torch.Tensor, shift: torch.Tensor | None = None) -> State:
    """The whole robot rotated about the world z axis (positions, orientation and velocities), then shifted."""
    base_pos = rotations.matvec3(rotation, state.base_pos)
    return State(
        base_pos=base_pos if shift is None else base_pos + shift,
        base_rot=rotations.matmul3(rotation, state.base_rot),
        base_lin_vel=rotations.matvec3(rotation, state.base_lin_vel),
        base_ang_vel=rotations.matvec3(rotation, state.base_ang_vel),
        joint_pos=state.joint_pos,
        joint_vel=state.joint_vel,
    )
