"""Tracking and velocity tasks: reward, termination, goal, critic input, observation."""

import math

import torch
from conftest import DEVICE, turned_about_z, yaw_rotation

from stairs_from_flat_ground.core.rotations import matvec3, yaw_mat
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.motion.library import CONTROL_DT
from stairs_from_flat_ground.tasks.observation import IDENTITY_6D
from stairs_from_flat_ground.tasks.tracking import MAX_STEP_REWARD, TrackingRewardCfg
from stairs_from_flat_ground.tasks.velocity import VelocityTask, VelocityTaskCfg


def _frames(setup, step: int = 13) -> torch.Tensor:
    return torch.arange(0, setup.motion.num_frames, step, device=DEVICE)


def _upright_frames(setup) -> torch.Tensor:
    """Frames where the reference stands (the R1 set also has crawling and lying clips)."""
    frames = _frames(setup)
    upright = (setup.motion.base_rot[frames][:, 2, 2] > 0.9) & (setup.motion.base_pos[frames][:, 2] > 0.6)
    return frames[upright]


def _zeros(frames, setup) -> torch.Tensor:
    return torch.zeros(frames.shape[0], setup.robot.num_joints, device=DEVICE)


def _lifted(state: State, height: float) -> State:
    return State(state.base_pos + torch.tensor([0.0, 0.0, height], device=DEVICE), state.base_rot,
                 state.base_lin_vel, state.base_ang_vel, state.joint_pos, state.joint_vel)  # fmt: skip


# ---------------------------------------------------------------------------------------------------- tracking
def test_reward_on_the_reference_is_the_maximum(r1):
    """On the reference: every tracking error is 0, the tracking term its maximum, and any offset lowers it."""
    tracking, frames = r1.tracking(), _frames(r1)
    state, action = r1.motion.reference_state(frames), _zeros(frames, r1)
    _, terms = tracking.reward_terms(state, frames, action, action, with_contact=False)
    for name in ("e_body_pos", "e_body_ori", "e_body_lin_vel", "e_body_ang_vel", "e_base_pos"):
        assert terms[name].max() < 1e-5, name  # orientation: arccos floor ~2e-6
    torch.testing.assert_close(terms["track"], torch.full_like(terms["track"], MAX_STEP_REWARD), atol=1e-6, rtol=0)
    _, lifted_terms = tracking.reward_terms(_lifted(state, 0.1), frames, action, action, with_contact=False)
    assert (lifted_terms["track"] < terms["track"]).all()


def test_reward_penalties(r1):
    tracking, frames = r1.tracking(), _frames(r1)
    state, action = r1.motion.reference_state(frames), _zeros(frames, r1)
    reward = tracking.reward(state, frames, action, action, with_contact=False)
    _, terms = tracking.reward_terms(state, frames, action, action + 1, with_contact=False)
    assert torch.equal(terms["action_rate"], torch.full_like(reward, float(r1.robot.num_joints)))
    penalized = tracking.reward(state, frames, action, action + 1, with_contact=False)
    torch.testing.assert_close(penalized, reward - 0.1 * r1.robot.num_joints * CONTROL_DT, atol=1e-6, rtol=0)
    # Joint limit: a joint 0.1 rad beyond its soft upper limit
    beyond = state.joint_pos.clone()
    beyond[:, 0] = tracking.soft_joint_pos_upper[0] + 0.1
    _, limit_terms = tracking.reward_terms(
        State(state.base_pos, state.base_rot, state.base_lin_vel, state.base_ang_vel, beyond, state.joint_vel),
        frames, action, action, with_contact=False,
    )  # fmt: skip
    assert (limit_terms["joint_limit"] >= 0.1 - 1e-5).all()


def test_contact_term(r1):
    """The contact term adds at most 2 x its weight per step and only when asked."""
    tracking, frames = r1.tracking(contact_reward_weight=0.25), _frames(r1)
    state, action = r1.motion.reference_state(frames), _zeros(frames, r1)
    without = tracking.reward(state, frames, action, action, with_contact=False)
    with_contact = tracking.reward(state, frames, action, action)
    assert ((with_contact - without) >= 0).all()
    assert ((with_contact - without) <= 0.25 * 2 * CONTROL_DT + 1e-6).all()
    assert math.isclose(tracking.max_training_step_reward, MAX_STEP_REWARD + 0.25 * 2 * CONTROL_DT)


def test_foot_height_term(r1):
    """The foot height term: training only, full weight on the reference, lower with the robot lifted (the heights are
    not anchored), and in the bound of the training reward."""
    reward_cfg = TrackingRewardCfg(foot_height_weight=1.0)
    tracking, frames = r1.tracking(reward=reward_cfg), _frames(r1)
    state, action = r1.motion.reference_state(frames), _zeros(frames, r1)
    without = tracking.reward(state, frames, action, action, with_contact=False)
    with_term, terms = tracking.reward_terms(state, frames, action, action)
    assert terms["e_foot_height"].max() < 1e-8
    torch.testing.assert_close(with_term - without, torch.full_like(without, CONTROL_DT), atol=1e-6, rtol=0)
    lifted = tracking.reward(_lifted(state, 0.05), frames, action, action)
    lifted_without = tracking.reward(_lifted(state, 0.05), frames, action, action, with_contact=False)
    torch.testing.assert_close(
        lifted - lifted_without, torch.full_like(without, math.exp(-1) * CONTROL_DT), atol=1e-5, rtol=0
    )
    assert math.isclose(tracking.max_training_step_reward, MAX_STEP_REWARD + CONTROL_DT)


def test_termination(r1):
    tracking, frames = r1.tracking(), _upright_frames(r1)
    state = r1.motion.reference_state(frames)
    assert frames.numel() > 50
    assert not tracking.termination(state, frames).any()
    assert tracking.soft_termination(state, frames).max() < 1e-3
    assert tracking.termination(_lifted(state, -0.3), frames).all()
    assert tracking.soft_termination(_lifted(state, -0.5), frames).min() > 0.99
    # Upside down (180 degrees about x): the z component of the base z axis changes sign
    tilt = torch.tensor([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]], device=DEVICE).expand_as(state.base_rot)
    tilted = State(state.base_pos, tilt @ state.base_rot, state.base_lin_vel, state.base_ang_vel,
                   state.joint_pos, state.joint_vel)  # fmt: skip
    assert tracking.termination(tilted, frames).all()


def test_velocity_in_robot_heading(r1):
    """A robot on the reference but turned about z: with the default, only the base terms see the heading offset; with
    BeyondMimic's reward, the body velocity terms see it too. Body positions are anchored either way."""
    frames = _frames(r1)
    turned = turned_about_z(
        r1.motion.reference_state(frames), yaw_rotation(torch.full((frames.shape[0],), 0.7, device=DEVICE))
    )
    action = _zeros(frames, r1)
    _, heading_terms = r1.tracking().reward_terms(turned, frames, action, action, with_contact=False)
    world = r1.tracking(reward=TrackingRewardCfg(velocity_in_robot_heading=False))
    _, world_terms = world.reward_terms(turned, frames, action, action, with_contact=False)
    for name in ("e_body_lin_vel", "e_body_ang_vel"):
        assert heading_terms[name].max() < 1e-8, name
        assert world_terms[name].mean() > 1e-2, name
    assert heading_terms["e_body_pos"].max() < 1e-8 and heading_terms["e_body_ori"].max() < 1e-5
    assert heading_terms["e_base_pos"].min() > 0  # the base terms are not anchored


def test_held_reference_is_still(r1):
    """On held steps the reference body velocities are 0: the velocity error is the robot's own body speed."""
    tracking, frames = r1.tracking(), _frames(r1)
    state, action = r1.motion.reference_state(frames), _zeros(frames, r1)
    still = torch.arange(frames.shape[0], device=DEVICE) % 2 == 0
    _, terms = tracking.reward_terms(state, frames, action, action, with_contact=False, reference_still=still)
    own_speed = (r1.kinematics.forward(state).lin_vel ** 2).sum(-1).mean(-1)
    torch.testing.assert_close(terms["e_body_lin_vel"][still], own_speed[still])
    assert terms["e_body_lin_vel"][~still].max() < 1e-6


def test_goal(r1):
    """The goal depends on the reference only, is heading-invariant, its stride keeps the size and the next frame."""
    tracking, frames = r1.tracking(), _frames(r1, 11)
    goal = tracking.goal(frames)
    assert goal.shape == (frames.shape[0], tracking.goal_dim)
    strided = r1.tracking(goal_stride=5).goal(frames)
    frame_dim = tracking.goal_dim // 10
    assert strided.shape == goal.shape and torch.equal(strided[:, :frame_dim], goal[:, :frame_dim])
    assert not torch.equal(strided, goal)
    # First goal frame: base offset to the next frame, its joints at GOAL_JOINT_POS_OFFSET
    next_frames = torch.minimum(frames + 1, r1.motion.clip_end_of(frames))
    torch.testing.assert_close(goal[:, 15 : 15 + r1.robot.num_joints], r1.motion.joint_pos[next_frames])


def test_policy_goal_base_position_error(r1):
    """Without the option the policy goal is the reference goal; with it, the base position error to the reference
    follows, in the robot's heading frame (0 on the reference or without a state)."""
    frames = _frames(r1, 11)
    state = r1.motion.reference_state(frames)
    plain = r1.tracking()
    assert torch.equal(plain.policy_goal(frames, state), plain.goal(frames))
    tracking = r1.tracking(goal_base_position_error=True)
    assert tracking.goal_dim == plain.goal_dim + 3
    on_reference = tracking.policy_goal(frames, state)
    assert on_reference.shape == (frames.shape[0], tracking.goal_dim)
    assert torch.equal(on_reference[:, :-3], plain.goal(frames))
    assert on_reference[:, -3:].abs().max() < 1e-5
    assert torch.equal(tracking.policy_goal(frames, None)[:, -3:], torch.zeros(frames.shape[0], 3, device=DEVICE))
    # The robot turned in place about its base and pushed 0.2 m along world x: error = -shift in its heading frame
    angle = torch.linspace(-3.0, 3.0, frames.shape[0], device=DEVICE)
    shift = torch.tensor([0.2, 0.0, 0.0], device=DEVICE)
    rotation = yaw_rotation(angle)
    moved = State(**{**state.__dict__, "base_rot": rotation @ state.base_rot, "base_pos": state.base_pos + shift})
    expected = matvec3(yaw_mat(moved.base_rot).transpose(-1, -2), -shift.expand_as(state.base_pos))
    torch.testing.assert_close(tracking.policy_goal(frames, moved)[:, -3:], expected)


def test_critic_input(r1):
    tracking, frames = r1.tracking(), _frames(r1)
    state = r1.motion.reference_state(frames)
    goal, xi = tracking.goal(frames), torch.zeros(frames.shape[0], r1.layout.dim, device=DEVICE)
    stopping = tracking.critic_input(state, frames, xi, goal, 0.99)
    assert stopping.shape == (frames.shape[0], tracking.critic_dim(r1.layout.dim))
    holding = tracking.critic_input(state, frames, xi, goal, 0.99, hold_last_frame=True)
    time_left = -tracking.goal_dim - 1
    steps_left = (r1.motion.clip_end_of(frames) - frames).float()
    torch.testing.assert_close(stopping[:, time_left], 1 - 0.99**steps_left)
    assert torch.all(holding[:, time_left] == 1)
    other = torch.ones(holding.shape[-1], dtype=torch.bool)
    other[time_left] = False
    assert torch.equal(holding[:, other], stopping[:, other])


def test_observation(r1):
    """Layout of the observation; the reference orientation is the identity for the velocity task."""
    frames = _frames(r1)
    state, action = r1.motion.reference_state(frames), _zeros(frames, r1)
    xi = torch.zeros(frames.shape[0], r1.layout.dim, device=DEVICE)
    observation = r1.observation.compute(state, action, xi, r1.motion.base_rot[frames])
    num_joints = r1.robot.num_joints
    assert observation.shape[-1] == r1.observation.dim
    torch.testing.assert_close(observation[:, :num_joints], state.joint_pos - r1.observation.default_joint_pos)
    torch.testing.assert_close(
        observation[:, -6:], torch.tensor(IDENTITY_6D, device=DEVICE).expand(frames.shape[0], 6), atol=1e-5, rtol=0
    )
    no_reference = r1.observation.compute(state, action, xi, None)
    assert torch.equal(no_reference[:, -6:], torch.tensor(IDENTITY_6D, device=DEVICE).expand(frames.shape[0], 6))
    noisy = r1.observation.add_noise(observation)
    assert ((noisy - observation).abs() <= r1.observation.noise + 1e-6).all()


# ---------------------------------------------------------------------------------------------------- velocity
def test_velocity_reward(r1):
    """A command equal to the robot's own planar velocity and yaw rate gives zero tracking errors and the largest
    command terms; another command lowers the reward."""
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot), r1.robot, r1.motion, r1.kinematics, r1.observation, DEVICE
    )
    frames = _frames(r1)
    state, action = r1.motion.reference_state(frames), _zeros(frames, r1)
    planar = matvec3(yaw_mat(state.base_rot).transpose(-1, -2), state.base_lin_vel)[:, :2]
    command = torch.cat((planar, state.base_ang_vel[:, 2:3]), -1)
    lin_error, yaw_error = velocity.tracking_errors(state, command)
    assert lin_error.abs().max() < 1e-6 and yaw_error.abs().max() < 1e-6
    _, terms = velocity.reward_terms(state, action, action, command)
    torch.testing.assert_close(terms["lin"], torch.ones_like(terms["lin"]))
    torch.testing.assert_close(terms["yaw"], torch.ones_like(terms["yaw"]))
    assert (
        velocity.reward(state, action, action, command + 0.5) < velocity.reward(state, action, action, command)
    ).all()
    assert velocity.reward(state, action, action, command).max() <= velocity.cfg.max_step_reward + 1e-6
    upright = _upright_frames(r1)
    standing = r1.motion.reference_state(upright)
    assert not velocity.fall(standing).any() and velocity.fall(_lifted(standing, -1.0)).all()


def test_velocity_fall_thresholds(r1):
    """fall_height and fall_tilt change the fall and its soft version, not the reset frames (None: default)."""
    default = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, fall_height=None, fall_tilt=None), r1.robot, r1.motion, r1.kinematics,
        r1.observation, DEVICE,
    )  # fmt: skip
    assert default.cfg == VelocityTaskCfg.for_robot(r1.robot)
    loose = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, fall_height=0.2, fall_tilt=1.0), r1.robot, r1.motion, r1.kinematics,
        r1.observation, DEVICE,
    )  # fmt: skip
    state = r1.motion.reference_state(_upright_frames(r1)[:1].expand(3))
    height = torch.tensor([0.6, 0.28, 0.1], device=DEVICE)
    assert default.fall(state, height).tolist() == [False, True, True]
    assert loose.fall(state, height).tolist() == [False, False, True]
    assert loose.soft_fall(state, height)[1] < 0.1 < 0.9 < default.soft_fall(state, height)[1]
    state.base_rot = state.base_rot.clone()
    state.base_rot[:, 2, 2] = 0.15  # ~81 deg
    assert default.fall(state, height)[0] and not loose.fall(state, height)[0]
    assert torch.equal(loose.reset_frames, default.reset_frames)


def test_velocity_progress_deficit(r1):
    """Relative progress deficit: 0 at the commanded velocity or faster, 1 standing still or backwards whatever the
    speed, half at half the speed, 0 for slow commands; it lowers the reward by weight x deficit x CONTROL_DT."""
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, progress_weight=-2.0), r1.robot, r1.motion, r1.kinematics, r1.observation,
        DEVICE,
    )  # fmt: skip
    command = torch.tensor([[0.5, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.6, 0.0], [0.4, 0.0, 0.0], [0.4, 0.0, 0.0],
                            [0.4, 0.0, 0.0], [0.05, 0.0, 0.0]], device=DEVICE)  # fmt: skip
    velocity_xy = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.3], [0.6, 0.0], [-0.3, 0.0], [0.2, 0.5],
                                [0.0, 0.0]], device=DEVICE)  # fmt: skip
    deficit = velocity.progress_deficit(velocity_xy - command[:, :2], command)
    torch.testing.assert_close(deficit, torch.tensor([1.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.0], device=DEVICE))
    frames = _frames(r1)[:1]
    state, action = r1.motion.reference_state(frames), _zeros(frames, r1)
    planar = matvec3(yaw_mat(state.base_rot).transpose(-1, -2), state.base_lin_vel)[:, :2]
    ahead = torch.tensor([1.0, 0.0], device=DEVICE)  # the command asks 1 m/s more forward than the robot walks
    slower = torch.cat((planar + ahead, state.base_ang_vel[:, 2:3]), -1)
    reward_on, terms = velocity.reward_terms(state, action, action, slower)
    velocity.cfg = VelocityTaskCfg.for_robot(r1.robot)
    reward_off, _ = velocity.reward_terms(state, action, action, slower)
    torch.testing.assert_close(reward_on - reward_off, -2.0 * terms["progress"] * CONTROL_DT)
    assert (terms["progress"] > 0).all()


def test_velocity_overspeed(r1):
    """Relative overspeed: 0 at the commanded velocity or slower, the excess over the command when faster, at most 1, 0
    for slow commands; it lowers the reward by weight x overspeed x CONTROL_DT, and is off by default."""
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, overspeed_weight=-2.0), r1.robot, r1.motion, r1.kinematics, r1.observation,
        DEVICE,
    )  # fmt: skip
    command = torch.tensor([[0.4, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, -0.4, 0.0],
                            [0.05, 0.0, 0.0]], device=DEVICE)  # fmt: skip
    velocity_xy = torch.tensor([[0.2, 0.0], [0.4, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, -0.6], [0.3, 0.0]], device=DEVICE)
    frames = _frames(r1)[:1].expand(len(command))
    state, action = r1.motion.reference_state(frames), _zeros(frames, r1)
    heading = yaw_mat(state.base_rot)
    state.base_lin_vel = matvec3(heading, torch.cat((velocity_xy, torch.zeros_like(command[:, :1])), -1))
    reward_on, terms = velocity.reward_terms(state, action, action, command)
    expected = torch.tensor([0.0, 0.0, 0.25, 1.0, 0.5, 0.0], device=DEVICE)
    torch.testing.assert_close(terms["overspeed"], expected, atol=1e-5, rtol=0)
    velocity.cfg = VelocityTaskCfg.for_robot(r1.robot)
    reward_off, terms_off = velocity.reward_terms(state, action, action, command)
    assert "overspeed" not in terms_off
    torch.testing.assert_close(reward_on - reward_off, -2.0 * expected * CONTROL_DT, atol=1e-5, rtol=0)


def test_velocity_forward_limit(r1):
    """set_forward_limit bounds the random forward commands without changing the encoder's command normalization."""
    cfg = VelocityTaskCfg.for_robot(r1.robot, command_range=((-1.0, 4.0), (-0.6, 0.6), (-1.5, 1.5)))
    velocity = VelocityTask(cfg, r1.robot, r1.motion, r1.kinematics, r1.observation, DEVICE)
    scale_before = velocity.command_scale.clone()
    velocity.set_forward_limit(2.5)
    commands = velocity.sample_random_commands(20000)
    assert commands[:, 0].max() <= 2.5 and commands[:, 0].max() > 2.4 and commands[:, 0].min() >= -1.0
    torch.testing.assert_close(velocity.command_scale, scale_before)


def test_velocity_reset_on_ground(r1):
    """reset_on_ground: the reset poses touch the ground (lowest sole corner at 0, or below if the reference already
    was), the frames in flight above their clip's floor are no reset frames, the others still are; off: unchanged."""
    off = VelocityTask(VelocityTaskCfg.for_robot(r1.robot), r1.robot, r1.motion, r1.kinematics, r1.observation, DEVICE)
    on = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, reset_on_ground=True), r1.robot, r1.motion, r1.kinematics, r1.observation,
        DEVICE,
    )  # fmt: skip
    assert (off.reset_height_offset == 0).all()
    torch.testing.assert_close(off.reset_state(off.reset_frames).base_pos,
                               r1.motion.reference_state(off.reset_frames).base_pos)  # fmt: skip
    # Fewer reset frames, all among the old ones
    assert 0 < len(on.reset_frames) < len(off.reset_frames)
    assert torch.isin(on.reset_frames, off.reset_frames).all()
    # Lowered by the height of the lowest sole corner: it ends on the ground
    motion, feet = r1.motion, on.feet
    before = on.lowest_sole_height(motion.body_pos[on.reset_frames][:, feet], motion.body_rot[on.reset_frames][:, feet])
    state = on.reset_state(on.reset_frames)
    shift = r1.motion.reference_state(on.reset_frames).base_pos - state.base_pos
    torch.testing.assert_close(shift[:, :2], torch.zeros_like(shift[:, :2]))
    torch.testing.assert_close(shift[:, 2], torch.relu(before))
    assert before.max() > 0.01  # the set has floating clips: the lowering does something
    # A frame of a jump (feet more than reset_flight_height above the floor of its clip) is gone
    excluded = off.reset_frames[~torch.isin(off.reset_frames, on.reset_frames)]
    all_lowest = on.lowest_sole_height(motion.body_pos[:, feet], motion.body_rot[:, feet])
    for frame in excluded[:: max(1, len(excluded) // 50)].tolist():  # a sample of them
        clip = motion.clip_of_frame[frame]
        floor = all_lowest[motion.clip_of_frame == clip].quantile(0.05)
        assert all_lowest[frame] > floor + on.cfg.reset_flight_height
