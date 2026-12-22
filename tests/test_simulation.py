"""Simulation: robot models, resets onto the reference, steps, domain randomization written into the model."""

import dataclasses

import mujoco
import pytest
import torch
from conftest import DEVICE, build_setup

from stairs_from_flat_ground.algo.reset_curriculum import ResetCurriculum, ResetCurriculumCfg
from stairs_from_flat_ground.robots import make_robot
from stairs_from_flat_ground.sim.environment import MimicEnvironment, ResetNoiseCfg

ROBOTS = ["r1"]
NUM_ENVS = 32


@pytest.mark.parametrize("name", ROBOTS)
def test_robot_model(name):
    """Self-collision geometry adds no mass and no contact in the default pose; every policy joint exists."""
    masses = []
    for self_collision in (False, True):
        robot = dataclasses.replace(make_robot(name), self_collision=self_collision)
        model = robot.entity_cfg().spec_fn().compile()
        data = mujoco.MjData(model)
        free_joint = next(j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
        data.qpos[model.jnt_qposadr[free_joint] + 2] = 1.5
        for joint_name, position in zip(robot.joint_names, robot.default_joint_pos_list, strict=True):
            data.qpos[model.joint(joint_name).qposadr[0]] = position
        mujoco.mj_forward(model, data)
        assert data.ncon == 0, (name, self_collision)
        masses.append(model.body_mass.sum())
    assert masses[0] == pytest.approx(masses[1])
    assert len(robot.action_scale_list) == len(robot.joint_names) == len(robot.default_joint_pos_list)


@pytest.fixture(scope="module", params=["r1"])
def setup(request):
    return build_setup(request.param)


def _environment(setup, training: bool) -> MimicEnvironment:
    """``training``: curriculum, randomization and reset noise; otherwise evaluation conditions."""
    tracking = setup.tracking()
    curriculum = ResetCurriculum(setup.motion, 0.99, ResetCurriculumCfg(), DEVICE) if training else None
    return MimicEnvironment(
        setup.robot, NUM_ENVS, tracking, setup.observation, setup.layout, DEVICE, curriculum=curriculum,
        randomize=training, reset_noise=ResetNoiseCfg() if training else None,
    )  # fmt: skip


def _clip_starts(setup) -> torch.Tensor:
    motion = setup.motion
    return motion.clip_start[torch.arange(NUM_ENVS, device=DEVICE) % motion.num_clips]


def test_reset_onto_the_reference(setup):
    """Exact starts put every world in the reference state of its frame (joints clamped to their limits)."""
    environment = _environment(setup, training=False)
    frames = _clip_starts(setup)
    environment.reset(torch.ones(NUM_ENVS, dtype=torch.bool, device=DEVICE), frames)
    reference = setup.motion.reference_state(frames)
    reference.joint_pos = reference.joint_pos.clamp(setup.kinematics.joint_pos_lower, setup.kinematics.joint_pos_upper)
    torch.testing.assert_close(environment.simulator.read_state().flatten(), reference.flatten(), atol=1e-4, rtol=0)
    assert torch.equal(environment.frame, frames)
    assert (environment.episode_step == 0).all() and (environment.previous_action == 0).all()


def test_step(setup):
    """A step advances the reference frame, labels the transition and ends the episodes at the clip end."""
    environment = _environment(setup, training=True)
    motion = setup.motion
    frames = torch.where(
        torch.arange(NUM_ENVS, device=DEVICE) < NUM_ENVS // 2,
        _clip_starts(setup),
        motion.clip_end[:1].expand(NUM_ENVS) - 1,
    )
    environment.reset(torch.ones(NUM_ENVS, dtype=torch.bool, device=DEVICE), frames)
    observation = environment.observe()
    assert observation.shape == (NUM_ENVS, setup.observation.dim) and torch.isfinite(observation).all()
    action = torch.zeros(NUM_ENVS, setup.robot.num_joints, device=DEVICE)
    transition = environment.step(action)
    assert torch.equal(transition.frame, frames)
    assert torch.isfinite(transition.reward).all() and torch.isfinite(transition.next_state.flatten()).all()
    at_clip_end = frames + 1 >= motion.clip_end_of(frames)
    assert torch.equal(transition.done & at_clip_end, at_clip_end)  # the clip end ends the episode
    assert torch.equal(transition.cut | ~transition.done, torch.ones_like(transition.done))  # every end is a cut
    assert (environment.frame[~at_clip_end] == frames[~at_clip_end] + 1).all()


def test_model_fields_follow_xi(setup):
    """Training setting: after resets, every world's model fields are the nominal ones changed by its xi."""
    environment = _environment(setup, training=True)
    robot = setup.robot
    for _ in range(3):
        environment.end_episodes(environment.step(torch.zeros(NUM_ENVS, robot.num_joints, device=DEVICE)))
        environment.reset(torch.rand(NUM_ENVS, device=DEVICE) < 0.5)
    sim, layout, xi = environment.simulator.sim, environment.layout, environment.xi
    randomization = robot.domain_randomization
    torso = environment.randomizer.torso_body
    actuators, dofs = environment.simulator.actuator_of_joint, environment.simulator.joint_dof_address
    robot_geoms = environment.randomizer.robot_geoms
    assert torch.equal(
        sim.model.geom_friction[:, robot_geoms, 0], layout.get(xi, "friction").expand(-1, len(robot_geoms))
    )
    torch.testing.assert_close(
        sim.model.body_ipos[:, torso], sim.get_default_field("body_ipos")[torso] + layout.get(xi, "com")
    )
    torch.testing.assert_close(
        sim.model.body_mass[:, torso], sim.get_default_field("body_mass")[torso] + layout.get(xi, "com_mass_add")[:, 0]
    )
    torch.testing.assert_close(
        sim.model.actuator_gainprm[:, actuators, 0],
        sim.get_default_field("actuator_gainprm")[actuators, 0] * layout.get(xi, "kp"),
    )
    torch.testing.assert_close(
        sim.model.actuator_biasprm[:, actuators, 2],
        sim.get_default_field("actuator_biasprm")[actuators, 2] * layout.get(xi, "kd"),
    )
    nominal_friction = sim.get_default_field("dof_frictionloss")[dofs]
    if randomization.joint_friction_scale_range is not None:
        expected_friction = nominal_friction * layout.get(xi, "frictionloss")
    elif randomization.joint_friction_add_range is not None:
        expected_friction = (nominal_friction + layout.get(xi, "frictionloss_add")).clamp(min=0.0)
    else:
        expected_friction = nominal_friction.expand_as(sim.model.dof_frictionloss[:, dofs])
    torch.testing.assert_close(sim.model.dof_frictionloss[:, dofs], expected_friction)
    expected_damping = (sim.get_default_field("dof_damping")[dofs] + layout.get(xi, "damping_add")).clamp(min=0.0)
    torch.testing.assert_close(sim.model.dof_damping[:, dofs], expected_damping)
    for name, (low, high) in (("joint_offset", (-0.01, 0.01)), ("delay", randomization.action_delay_substeps)):
        values = layout.get(xi, name)
        assert (values >= low).all() and (values <= high).all(), name


def test_joint_offset_override():
    """--robot-overrides.joint-offset sets the encoder-offset half-range (also without physics randomization)."""
    from stairs_from_flat_ground.components import build_robot
    from stairs_from_flat_ground.config import PRESETS, RobotOverrides

    cfg = dataclasses.replace(PRESETS["flat"][1], robot="r1")
    assert build_robot(cfg).domain_randomization.joint_offset == 0.01
    for randomize_physics in (True, False):
        overrides = RobotOverrides(joint_offset=0.03, randomize_physics=randomize_physics)
        robot = build_robot(dataclasses.replace(cfg, robot_overrides=overrides))
        assert robot.domain_randomization.joint_offset == 0.03


def test_torso_com_override_without_physics_randomization():
    """--robot-overrides.torso-com-range is kept with --robot-overrides.no-randomize-physics (offsets + CoM only)."""
    from stairs_from_flat_ground.components import build_robot
    from stairs_from_flat_ground.config import PRESETS, RobotOverrides

    cfg = dataclasses.replace(PRESETS["flat"][1], robot="r1")
    overrides = RobotOverrides(randomize_physics=False, torso_com_range=(0.05, 0.03, 0.03), joint_offset=0.05)
    randomization = build_robot(dataclasses.replace(cfg, robot_overrides=overrides)).domain_randomization
    assert randomization.torso_com_range == ((-0.05, 0.05), (-0.03, 0.03), (-0.03, 0.03))
    assert randomization.joint_offset == 0.05
    assert randomization.friction_range == (1.0, 1.0)
    assert randomization.torso_mass_add is None and randomization.pd_gain_scale_range is None
    assert randomization.push is not None
