"""Rotations, robot state and forward kinematics (against MuJoCo)."""

import math

import mujoco
import numpy as np
import pytest
import torch
from conftest import DEVICE, random_rotations, random_state, turned_about_z, yaw_rotation

from stairs_from_flat_ground.core import rotations
from stairs_from_flat_ground.core.kinematics import Kinematics
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.robots import make_robot

IDENTITY = torch.eye(3, device=DEVICE)


# ---------------------------------------------------------------------------------------------------- rotations
def test_quaternions():
    rot = random_rotations(1000)
    torch.testing.assert_close(
        rotations.matmul3(rot, rot.transpose(-1, -2)), IDENTITY.expand(1000, 3, 3), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(torch.linalg.det(rot), torch.ones(1000, device=DEVICE), atol=1e-5, rtol=0)
    quat = rotations.mat_to_quat(rot)
    assert (quat[:, 0] >= 0).all()
    torch.testing.assert_close(rotations.quat_to_mat(quat), rot, atol=1e-5, rtol=0)


def test_matrix_products():
    a, b, v = random_rotations(100), torch.randn(100, 3, 3, device=DEVICE), torch.randn(100, 3, device=DEVICE)
    torch.testing.assert_close(rotations.matmul3(a, b), torch.einsum("nij,njk->nik", a, b), atol=1e-6, rtol=0)
    torch.testing.assert_close(rotations.matvec3(a, v), torch.einsum("nij,nj->ni", a, v), atol=1e-6, rtol=0)


def test_exp_log():
    axis = torch.nn.functional.normalize(torch.randn(1000, 3, device=DEVICE), dim=-1)
    angle = torch.rand(1000, device=DEVICE) * 3.0  # below pi: the logarithm is unique
    rotvec = axis * angle.unsqueeze(-1)
    rot = rotations.so3_exp(rotvec)
    torch.testing.assert_close(rot, rotations.axis_angle_to_mat(axis, angle), atol=1e-5, rtol=0)
    torch.testing.assert_close(rotations.so3_log(rot), rotvec, atol=1e-4, rtol=0)
    # Squared angle between two rotations
    base = random_rotations(1000)
    torch.testing.assert_close(rotations.rot_angle_sq(base, rotations.matmul3(base, rot)), angle**2, atol=1e-3, rtol=0)
    # Small angles stay accurate
    small = 1e-4 * torch.randn(100, 3, device=DEVICE)
    torch.testing.assert_close(rotations.so3_log(rotations.so3_exp(small)), small, atol=1e-6, rtol=0)


def test_heading():
    """yaw_mat keeps the heading about the world z axis and drops the tilt."""
    heading = torch.rand(500, device=DEVICE) * 2 * math.pi - math.pi
    tilt_axis = torch.nn.functional.normalize(
        torch.randn(500, 3, device=DEVICE) * torch.tensor([1.0, 1.0, 0.0], device=DEVICE), dim=-1
    )
    tilt = rotations.axis_angle_to_mat(tilt_axis, torch.rand(500, device=DEVICE) * 0.5)
    rot = rotations.matmul3(yaw_rotation(heading), tilt)
    torch.testing.assert_close(rotations.yaw_mat(rot), yaw_rotation(heading), atol=2e-2, rtol=0)
    turn = yaw_rotation(torch.full((500,), 0.7, device=DEVICE))
    torch.testing.assert_close(
        rotations.yaw_mat(rotations.matmul3(turn, rot)),
        rotations.matmul3(turn, rotations.yaw_mat(rot)),
        atol=1e-5,
        rtol=0,
    )


def test_6d_and_slerp():
    assert torch.equal(rotations.mat_to_6d(IDENTITY), torch.tensor([1.0, 0, 0, 1, 0, 0], device=DEVICE))
    quat_0, quat_1 = rotations.mat_to_quat(random_rotations(200)), rotations.mat_to_quat(random_rotations(200))
    torch.testing.assert_close(
        rotations.quat_slerp(quat_0, quat_1, torch.zeros(200, device=DEVICE)), quat_0, atol=1e-5, rtol=0
    )
    end = rotations.quat_slerp(quat_0, quat_1, torch.ones(200, device=DEVICE))
    torch.testing.assert_close(rotations.quat_to_mat(end), rotations.quat_to_mat(quat_1), atol=1e-5, rtol=0)
    # The midpoint is half the angle away from both ends
    middle = rotations.quat_to_mat(rotations.quat_slerp(quat_0, quat_1, torch.full((200,), 0.5, device=DEVICE)))
    rot_0, rot_1 = rotations.quat_to_mat(quat_0), rotations.quat_to_mat(quat_1)
    torch.testing.assert_close(
        rotations.rot_angle_sq(rot_0, middle), rotations.rot_angle_sq(rot_0, rot_1) / 4, atol=1e-3, rtol=0
    )


# ---------------------------------------------------------------------------------------------------- state
def test_state_layout():
    state = random_state(8, 22)
    flat = state.flatten()
    assert flat.shape == (8, State.flat_dim(22))
    # The rotation is stored as a quaternion: equal up to rounding
    torch.testing.assert_close(State.from_flat(flat).flatten(), flat, atol=1e-6, rtol=0)
    stacked = State.stack([state, state.detach()], 0)
    assert stacked.joint_pos.shape == (2, 8, 22)
    assert stacked.merge_leading_dims().joint_pos.shape == (16, 22)
    assert torch.equal(stacked.select(1).base_pos, state.base_pos)


def test_heading_invariant_features():
    """The features do not change when the robot is turned about the vertical and moved horizontally."""
    state = random_state(64, 22)
    turned = turned_about_z(
        state,
        yaw_rotation(torch.rand(64, device=DEVICE) * 6),
        torch.randn(64, 3, device=DEVICE) * torch.tensor([1.0, 1.0, 0.0], device=DEVICE),
    )
    features = state.heading_invariant_features()
    assert features.shape[-1] == State.heading_invariant_dim(22)
    torch.testing.assert_close(turned.heading_invariant_features(), features, atol=1e-4, rtol=0)


# ---------------------------------------------------------------------------------------------------- kinematics
@pytest.mark.parametrize("name", ["r1"])
def test_forward_kinematics_matches_mujoco(name):
    """Positions, orientations and velocities of every body = MuJoCo's (mj_forward, mj_objectVelocity)."""
    robot = make_robot(name)
    kinematics = Kinematics(robot.mjcf_path, robot.joint_names, robot.tracked_bodies, DEVICE)
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    data = mujoco.MjData(model)
    num = 8
    state = random_state(num, robot.num_joints)
    state.joint_pos = 0.5 * state.joint_pos
    bodies = kinematics.forward(state, all_bodies=True)
    free_joint = next(j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    qpos_address, dof_address = model.jnt_qposadr[free_joint], model.jnt_dofadr[free_joint]
    quat = rotations.mat_to_quat(state.base_rot).cpu().numpy()
    for i in range(num):
        data.qpos[qpos_address : qpos_address + 3] = state.base_pos[i].cpu().numpy()
        data.qpos[qpos_address + 3 : qpos_address + 7] = quat[i]
        data.qvel[dof_address : dof_address + 3] = state.base_lin_vel[i].cpu().numpy()
        # MuJoCo's free-joint angular velocity is in the body frame
        data.qvel[dof_address + 3 : dof_address + 6] = (state.base_rot[i].T @ state.base_ang_vel[i]).cpu().numpy()
        for index, joint_name in enumerate(robot.joint_names):
            joint = model.joint(joint_name)
            data.qpos[joint.qposadr[0]] = state.joint_pos[i, index].item()
            data.qvel[joint.dofadr[0]] = state.joint_vel[i, index].item()
        mujoco.mj_forward(model, data)
        velocity = np.zeros(6)
        for local, body_name in enumerate(kinematics.body_names):
            body = model.body(body_name).id
            np.testing.assert_allclose(bodies.pos[i, local].cpu().numpy(), data.xpos[body], atol=1e-4)
            np.testing.assert_allclose(bodies.rot[i, local].cpu().numpy(), data.xmat[body].reshape(3, 3), atol=1e-4)
            # At the body frame origin (XBODY; BODY is the centre of mass), world orientation
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
            np.testing.assert_allclose(bodies.ang_vel[i, local].cpu().numpy(), velocity[:3], atol=1e-3)
            np.testing.assert_allclose(bodies.lin_vel[i, local].cpu().numpy(), velocity[3:], atol=1e-3)
    # Tracked bodies: the subset in tracked_bodies order
    tracked = kinematics.forward(state)
    assert torch.equal(tracked.pos, bodies.pos[:, kinematics.tracked_index])
