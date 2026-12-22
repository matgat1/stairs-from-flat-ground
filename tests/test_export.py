"""Deployment modules: a robot on the reference, observed as the deployment does, gets the training policy's action."""

import pytest
import torch
from conftest import DEVICE, make_test_robot

from stairs_from_flat_ground.config import PolicyCfg, TrainCfg
from stairs_from_flat_ground.export.deploy import joints_section
from stairs_from_flat_ground.export.velocity_policy import DeployVelocityPolicy

HISTORY = 10


def _components(velocity: bool, motion_files=None, use_terrain: bool = False, decoder_scan: bool = False):
    from stairs_from_flat_ground.components import build_components

    cfg = TrainCfg(robot="r1", device=DEVICE, motion_dir=make_test_robot().motion_dir,
                   num_velocity_envs=128 if velocity else 0, use_terrain=use_terrain,
                   policy=PolicyCfg(encoder_hidden=(64, 32), decoder_hidden=(64, 32), velocity_encoder_hidden=(32, 32),
                                    reference_skip=False, decoder_scan=decoder_scan))  # fmt: skip
    components = build_components(cfg, motion_files=motion_files)
    components.policy.autocast_dtype = None
    with torch.no_grad():  # a policy whose output depends on its inputs
        for parameter in components.policy.parameters():
            parameter.normal_(0, 0.1)
    return components


def _deploy_terms(components, frames, last_action):
    """the deployment terms (batch, history, size) of the reference states of ``frames`` (batch, history)."""
    state = components.motion.reference_state(frames.flatten())
    xi = torch.zeros(frames.numel(), components.layout.dim, device=DEVICE)
    observation = components.observation.compute(state, last_action.flatten(0, 1), xi, None)
    num_joints = components.robot.num_joints
    sizes = (num_joints, num_joints, 3, 3, num_joints)
    terms = torch.split(observation[:, : sum(sizes)], sizes, -1)
    return [term.reshape(frames.shape + (-1,)) for term in terms], state


def _flat(terms):
    """the deployment's term-major flat observation."""
    return torch.cat([term.flatten(1) for term in terms], -1)


def test_velocity_policy():
    components = _components(velocity=True)
    frames = torch.arange(HISTORY, device=DEVICE).expand(4, -1) + 100 * torch.arange(4, device=DEVICE).unsqueeze(-1)
    last_action = torch.randn(4, HISTORY, components.robot.num_joints, device=DEVICE)
    terms, _ = _deploy_terms(components, frames, last_action)
    command = torch.randn(4, 3, device=DEVICE)
    module = DeployVelocityPolicy(components.policy.eval(), components.robot.num_joints).to(DEVICE).eval()
    deployed = module(_flat(terms + [command.unsqueeze(1).expand(-1, HISTORY, -1)]))
    xi = torch.zeros(frames.numel(), components.layout.dim, device=DEVICE)
    state = components.motion.reference_state(frames.flatten())
    training_observation = components.velocity.compute_observation(state, last_action.flatten(0, 1), xi)
    expected, _ = components.policy.forward_velocity(training_observation.view(4, HISTORY, -1), command)
    torch.testing.assert_close(deployed, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("decoder_scan", [False, True])
def test_velocity_policy_with_scan(decoder_scan):
    """A --use-terrain run: the height scan is the last term, its last frame goes to the velocity encoder (and to the
    decoder)."""
    components = _components(velocity=True, use_terrain=True, decoder_scan=decoder_scan)
    policy = components.policy.eval()
    assert policy.scan_dim > 0
    frames = torch.arange(HISTORY, device=DEVICE).expand(4, -1) + 100 * torch.arange(4, device=DEVICE).unsqueeze(-1)
    last_action = torch.randn(4, HISTORY, components.robot.num_joints, device=DEVICE)
    terms, _ = _deploy_terms(components, frames, last_action)
    command = torch.randn(4, 3, device=DEVICE)
    scan = torch.randn(4, HISTORY, policy.scan_dim, device=DEVICE) * 0.1
    module = DeployVelocityPolicy(policy, components.robot.num_joints).to(DEVICE).eval()
    deployed = module(_flat(terms + [command.unsqueeze(1).expand(-1, HISTORY, -1), scan]))
    xi = torch.zeros(frames.numel(), components.layout.dim, device=DEVICE)
    state = components.motion.reference_state(frames.flatten())
    training_observation = components.velocity.compute_observation(state, last_action.flatten(0, 1), xi)
    expected, _ = policy.forward_velocity(training_observation.view(4, HISTORY, -1), command, scan=scan[:, -1])
    torch.testing.assert_close(deployed, expected, atol=1e-5, rtol=0)


def test_joints_section():
    components = _components(velocity=False)
    robot = components.robot
    joints = joints_section(robot)
    controlled = [joint for joint in joints if joint["controlled"]]
    assert [joint["name"] for joint in controlled] == list(robot.joint_names)
    assert [joint["action_scale"] for joint in controlled] == robot.action_scale_list
    assert all(joint["kp"] > 0 and joint["kd"] > 0 for joint in controlled)
