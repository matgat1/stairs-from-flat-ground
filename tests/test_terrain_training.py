"""World-model training on stair terrains (``--use-terrain``): scans, features, environment, buffer, networks."""

import dataclasses
import json
import math
import os

import numpy as np
import pytest
import torch
from conftest import DEVICE, random_state

from stairs_from_flat_ground.algo.mirror import Mirror
from stairs_from_flat_ground.algo.replay_buffer import ReplayBuffer
from stairs_from_flat_ground.algo.reset_curriculum import ResetCurriculum, ResetCurriculumCfg
from stairs_from_flat_ground.core.height_map import HeightMap
from stairs_from_flat_ground.core.rotations import so3_exp
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.models.policy import Policy
from stairs_from_flat_ground.models.world_model import WorldModel
from stairs_from_flat_ground.motion.clip_terrain import TerrainBox, terrain_height
from stairs_from_flat_ground.motion.library import MotionLibrary
from stairs_from_flat_ground.sim.environment import MimicEnvironment
from stairs_from_flat_ground.sim.terrain import TERRAIN_TYPES, StairsTerrainCfg, TerrainCfg, types_by_share
from stairs_from_flat_ground.tasks.height_scan import HeightScanCfg, ScanNoiseCfg
from stairs_from_flat_ground.tasks.terrain_sensing import TerrainSensing
from stairs_from_flat_ground.tasks.tracking import TrackingTask
from stairs_from_flat_ground.tasks.velocity import VelocityTask, VelocityTaskCfg

RESOLUTION = 0.01
NO_DELAY = ScanNoiseCfg(max_delay_steps=0)


def side_step_map(step_y: float, height: float, side: float = 1.0) -> HeightMap:
    """Flat ground at 0, ``height`` where side x y >= side x step_y, on [-2, 2] x [-2, 2]."""
    num = round(4 / RESOLUTION)
    y = -2 + (torch.arange(num) + 0.5) * RESOLUTION
    heights = torch.where(side * y >= step_y, height, 0.0)[None, :].expand(num, num).contiguous()
    return HeightMap(heights.to(DEVICE), (-2.0, -2.0), RESOLUTION, -5.0)


def test_scan_mirror(r1):
    """The mirrored scan of a state is the scan of the mirrored state on the mirrored terrain."""
    terrain = TerrainSensing(side_step_map(0.123, 0.1), HeightScanCfg(), NO_DELAY, DEVICE)
    mirrored_terrain = TerrainSensing(side_step_map(0.123, 0.1, side=-1.0), HeightScanCfg(), NO_DELAY, DEVICE)
    state = random_state(16, r1.robot.num_joints)
    state.base_pos = state.base_pos * torch.tensor([0.3, 0.3, 0.0], device=DEVICE) + torch.tensor(
        [0.0, 0.0, 0.8], device=DEVICE
    )
    origin = torch.zeros(16, 3, device=DEVICE)
    mirror = Mirror(r1.robot, r1.layout, DEVICE)
    scan = terrain.scan(state, origin)
    assert scan.shape == (16, terrain.dim) and (scan > -0.75).any() and (scan < -0.75).any()
    torch.testing.assert_close(terrain.mirror(scan), mirrored_terrain.scan(mirror.state(state), origin))


def test_base_height_and_noisy_scan(r1):
    """Base height above the terrain under the base, through the terrain origin; the noisy scan stays near the exact
    one (pose errors within their ranges)."""
    terrain = TerrainSensing(side_step_map(0.0, 0.2), HeightScanCfg(), NO_DELAY, DEVICE)
    state = random_state(2, r1.robot.num_joints)
    state.base_pos = torch.tensor([[0.0, -0.5, 0.7], [0.0, 0.3, 0.6]], device=DEVICE)
    origin = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.2, 0.3]], device=DEVICE)
    assert terrain.base_height(state, origin).tolist() == pytest.approx([0.7, 0.6 + 0.3 - 0.2])
    upright = State(
        base_pos=state.base_pos,
        base_rot=so3_exp(torch.zeros(2, 3, device=DEVICE)),
        base_lin_vel=state.base_lin_vel,
        base_ang_vel=state.base_ang_vel,
        joint_pos=state.joint_pos,
        joint_vel=state.joint_vel,
    )
    exact = terrain.scan(upright, origin)
    noisy = terrain.noisy_scan(upright, origin, terrain.draw_errors(2))
    # Flat away from the step: only the height error and the cell noise
    assert (noisy[0] - exact[0]).abs().max() <= NO_DELAY.position[2] + NO_DELAY.cell + 1e-6


def test_features_with_scan(r1):
    """Without a scan the features are unchanged; with one, the scan replaces the base z and comes last."""
    num_joints = r1.robot.num_joints
    state = random_state(4, num_joints)
    plain = state.heading_invariant_features()
    assert plain.shape[-1] == State.heading_invariant_dim(num_joints) and torch.equal(plain[:, 0], state.base_pos[:, 2])
    scan = torch.randn(4, 7, device=DEVICE)
    with_scan = state.heading_invariant_features(scan)
    assert with_scan.shape[-1] == State.heading_invariant_dim(num_joints, 7)
    assert torch.equal(with_scan[:, :-7], plain[:, 1:]) and torch.equal(with_scan[:, -7:], scan)


def test_networks_take_the_scan(r1):
    """The world model and the velocity encoder take the scan exactly when built with a scan input."""
    num_joints, scan_dim = r1.robot.num_joints, 11
    model = WorldModel(num_joints, r1.layout.dim, use_previous_action=True, hidden=(64,), scan_dim=scan_dim).to(DEVICE)
    state = random_state(4, num_joints)
    action = torch.zeros(4, num_joints, device=DEVICE)
    xi = torch.zeros(4, r1.layout.dim, device=DEVICE)
    scan = torch.randn(4, scan_dim, device=DEVICE)
    assert torch.isfinite(model.step(state, action, action, xi, scan).flatten()).all()
    with pytest.raises(AssertionError):
        model.step(state, action, action, xi)
    policy = Policy(
        r1.observation.dim, 30, num_joints, history_length=2, encoder_hidden=(32,), decoder_hidden=(32,),
        velocity_encoder_hidden=(32,), command_scale=(1.0, 1.0, 1.0), scan_dim=scan_dim,
    ).to(DEVICE)  # fmt: skip
    history = torch.randn(4, 2, r1.observation.dim, device=DEVICE)
    command = torch.randn(4, 3, device=DEVICE)
    action, latent = policy.forward_velocity(history, command, scan=scan)
    assert action.shape == (4, num_joints) and latent.shape == (4, 32)
    # The scan changes the latent (the encoder reads it)
    assert not torch.allclose(policy.encode_command(history, command, scan + 1.0), latent)
    with pytest.raises(AssertionError):
        policy.encode_command(history, command)


def test_decoder_scan(r1):
    """With ``decoder_scan`` the scan changes the action at a fixed latent, in both interfaces, and mixed batches agree
    with them; without it the tracking action needs no scan and ignores it."""
    num_joints, scan_dim = r1.robot.num_joints, 11
    settings = dict(
        history_length=2, encoder_hidden=(32,), decoder_hidden=(32,), velocity_encoder_hidden=(32,),
        command_scale=(1.0, 1.0, 1.0), autocast_dtype=None, scan_dim=scan_dim,
    )  # fmt: skip
    history = torch.randn(8, 2, r1.observation.dim, device=DEVICE)
    goal, command = torch.randn(8, 30, device=DEVICE), torch.randn(8, 3, device=DEVICE)
    scan = torch.randn(8, scan_dim, device=DEVICE)
    blind = Policy(r1.observation.dim, 30, num_joints, **settings).to(DEVICE)
    assert torch.equal(blind(history, goal), blind(history, goal, scan))
    policy = Policy(r1.observation.dim, 30, num_joints, decoder_scan=True, **settings).to(DEVICE)
    action = policy(history, goal, scan)
    assert not torch.allclose(policy(history, goal, scan + 1.0), action)
    with pytest.raises(AssertionError):
        policy(history, goal)
    is_velocity = torch.arange(8, device=DEVICE) < 4
    mixed = policy.forward_mixed(history, goal, command, is_velocity, scan)
    torch.testing.assert_close(mixed[4:], action[4:])
    torch.testing.assert_close(mixed[:4], policy.forward_velocity(history, command, scan=scan)[0][:4])
    # The tracking return trains the scan input of the decoder
    action.square().sum().backward()
    assert (policy.decoder[0].weight.grad[:, -scan_dim:] != 0).any()


def test_types_by_share():
    types = types_by_share(12, (0.2, 0.4, 0.4), DEVICE)
    assert types.tolist() == [0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]


def test_terrain_environment(r1):
    """Tracking worlds stand on the flat border at their reference state; velocity worlds start on their spawn platform
    at the reference height above it, take random commands only on a staircase, and move between levels; the
    transitions carry their terrain origin into the replay buffer."""
    num_envs, num_velocity_envs = 16, 12
    num_tracking = num_envs - num_velocity_envs
    terrain = TerrainCfg(stairs=StairsTerrainCfg(num_levels=3))
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, reference_probability=1.0), r1.robot, r1.motion, r1.kinematics,
        r1.observation, DEVICE,
    )  # fmt: skip
    robot = dataclasses.replace(
        r1.robot,
        domain_randomization=dataclasses.replace(
            r1.robot.domain_randomization.without_physics_randomization(), push=None
        ),
    )
    environment = MimicEnvironment(
        robot, num_envs, r1.tracking(), r1.observation, r1.layout, DEVICE,
        curriculum=ResetCurriculum(r1.motion, 0.99, ResetCurriculumCfg(), DEVICE), velocity=velocity,
        num_velocity_envs=num_velocity_envs, randomize=False, reset_noise=None, terrain=terrain,
    )  # fmt: skip
    environment.simulator.forward()
    sensing, curriculum = environment.terrain_sensing, environment.terrain_curriculum
    state = environment.simulator.read_state()
    origin = environment.terrain_origin.clone()
    reference = r1.motion.reference_state(environment.frame)
    is_velocity = environment.is_velocity_world

    # Tracking worlds: at the tracking origin, on flat ground at height 0, in their reference state
    assert torch.equal(origin[:num_tracking], torch.tensor(terrain.tracking_origin(), device=DEVICE).expand(4, 3))
    tracking_base = (state.base_pos + origin)[:num_tracking]
    assert torch.all(sensing.height_map.height(tracking_base[:, :2]) == 0.0)
    torch.testing.assert_close(state.base_pos[:num_tracking], reference.base_pos[:num_tracking], atol=1e-4, rtol=0)
    # Velocity worlds: on their sub-terrain's platform, at the reference height above it
    expected_types = types_by_share(num_velocity_envs, terrain.stairs.type_shares, DEVICE)
    assert torch.equal(curriculum.terrain_type[num_tracking:], expected_types)
    torch.testing.assert_close(
        origin[num_tracking:],
        curriculum.terrain_origins[curriculum.level, curriculum.terrain_type][num_tracking:],
    )
    assert state.base_pos[num_tracking:, :2].abs().max() <= terrain.spawn_radius + 1e-5
    torch.testing.assert_close(
        sensing.base_height(state, origin)[num_tracking:], reference.base_pos[num_tracking:, 2], atol=1e-4, rtol=0
    )
    # The exact scan's point under the base is minus the base height (up to the 2 cm map cells near a riser)
    scan = sensing.scan(state, origin)
    num_x, num_y = terrain.height_scan.shape
    center = round(-terrain.height_scan.x_range[0] / terrain.height_scan.spacing) * num_y + num_y // 2
    assert torch.allclose(-scan[:, center], sensing.base_height(state, origin), atol=1e-4)
    assert environment.policy_scan().shape == (num_envs, sensing.dim)
    # Commands: from the clips everywhere but on the staircases
    on_stairs = is_velocity & (curriculum.terrain_type != TERRAIN_TYPES.index("flat"))
    assert torch.equal(environment.command_from_reference, is_velocity & ~on_stairs)
    # stairs_command_range: the stair worlds draw every command in their own range (or stand), the others unchanged
    low, high = torch.tensor([0.2, -0.1, -0.3], device=DEVICE), torch.tensor([0.6, 0.1, 0.3], device=DEVICE)
    environment.stairs_command_range = (low, high)
    for _ in range(20):
        command, from_reference = environment._draw_command_source(environment.frame)
        stairs_command = command[on_stairs]
        in_range = ((stairs_command >= low) & (stairs_command <= high)).all(-1) | (stairs_command == 0).all(-1)
        assert in_range.all() and not from_reference[on_stairs].any()
        assert torch.equal(
            from_reference[is_velocity & ~on_stairs], torch.ones_like(from_reference[is_velocity & ~on_stairs])
        )
    environment.stairs_command_range = None

    # A step: the transition carries the terrain origin, the buffer keeps it
    action = torch.zeros(num_envs, robot.num_joints, device=DEVICE)
    transition = environment.step(action)
    assert torch.equal(transition.terrain_origin, origin) and not transition.terminated.any()
    buffer = ReplayBuffer(8, num_envs, robot.num_joints, r1.layout.dim, True, DEVICE, terrain=True)
    buffer.add(transition)
    buffer.advance_host()
    windows = buffer.sample_windows(32, 1)
    starts = buffer.sample_starts(32, 2, num_tracking, num_envs)
    world_origins = origin.unsqueeze(0)
    assert (windows.terrain_origin.unsqueeze(-2) == world_origins).all(-1).any(-1).all()
    assert (starts.terrain_origin.unsqueeze(-2) == world_origins[:, num_tracking:]).all(-1).any(-1).all()

    # Curriculum: world 4 crossed its staircase (up), world 5 fell (down), the tracking worlds stay put
    environment.progress.max_extent.copy_(torch.where(torch.arange(num_envs, device=DEVICE) == 4, 3.5, 0.5))
    done = torch.zeros(num_envs, dtype=torch.bool, device=DEVICE)
    done[[0, 4, 5]] = True
    terminated = torch.zeros_like(done)
    terminated[[0, 5]] = True
    level_before = curriculum.level.clone()
    environment.end_episodes(dataclasses.replace(transition, done=done, terminated=terminated))
    moved = curriculum.level - level_before
    assert moved[4].item() == 1 or level_before[4].item() == terrain.stairs.num_levels - 1
    assert moved[5].item() == -min(level_before[5].item(), 1)
    assert (moved[:num_tracking] == 0).all() and (moved[6:] == 0).all()
    assert torch.equal(environment.terrain_origin[:num_tracking], origin[:num_tracking])


def test_fall_above_the_terrain(r1):
    """The velocity fall reads the given height above the terrain instead of the base z."""
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot), r1.robot, r1.motion, r1.kinematics, r1.observation, DEVICE
    )
    state = random_state(2, r1.robot.num_joints)
    state.base_rot = so3_exp(torch.zeros(2, 3, device=DEVICE))
    state.base_pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], device=DEVICE)  # 1.5 m above the spawn point
    height = torch.tensor([0.1, 0.7], device=DEVICE)
    assert velocity.fall(state, height).tolist() == [True, False]
    assert not velocity.fall(state).any()
    assert velocity.soft_fall(state, height)[0] > 0.9 > velocity.soft_fall(state, height)[1]
    assert math.isclose(float(velocity.soft_fall(state)[0]), float(velocity.soft_fall(state)[1]))


# ---------------------------------------------------------------------------------------------- clips on terrain
def write_clip_on_a_box(directory, robot, height: float = 0.1, frames: int = 45):
    """A clip on terrain in ``directory``: the first frames of a standing clip (put on the ground by ``load_motion``),
    moved to start at the origin and raised by ``height``, standing on a 1.2 m box of that height centered under it."""
    clip = robot.load_motion(os.path.join(robot.motion_dir, "stand.csv"))
    base_pos = clip.base_pos[:frames] - np.array([*clip.base_pos[0, :2], -height])
    quat_xyzw = np.concatenate((clip.base_quat[:frames, 1:], clip.base_quat[:frames, :1]), -1)
    rows = np.concatenate((base_pos, quat_xyzw, clip.joint_pos[:frames]), -1)
    np.savetxt(os.path.join(directory, "on_a_box.csv"), rows, delimiter=",")
    os.makedirs(os.path.join(directory, "terrain"))
    box = {"name": "box", "center": [0.0, 0.0, height / 2], "half_size": [0.6, 0.6, height / 2],
           "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "top": height}  # fmt: skip
    with open(os.path.join(directory, "terrain", "on_a_box.json"), "w") as file:
        json.dump({"ground_z": 0.0, "boxes": [box]}, file)


def test_clip_terrain_height():
    box = TerrainBox((1.0, 0.0, 0.1), (0.5, 0.2, 0.1), math.pi / 2)  # turned a quarter: 0.4 m along x, 1 m along y
    points = np.array([[1.0, 0.0], [1.15, 0.0], [1.25, 0.0], [1.0, 0.45], [1.0, 0.55]])
    np.testing.assert_allclose(terrain_height((box,), points), [0.2, 0.2, 0.0, 0.2, 0.0])
    np.testing.assert_allclose(box.quat_wxyz, [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)])


def test_clips_on_terrain(r1, tmp_path):
    """A clip with a terrain file: loaded without the ground correction, its reference feet stand on its scene; the
    tracking worlds playing it stand at its scene, which the height map holds; the velocity worlds never start from it.
    """
    height = 0.1
    write_clip_on_a_box(str(tmp_path), r1.robot, height)
    motion = MotionLibrary(r1.robot, r1.kinematics, r1.robot.motion_dir, DEVICE, None, (str(tmp_path),))
    clip = motion.num_clips - 1
    assert motion.clip_names[clip] == "on_a_box" and motion.clip_on_terrain.tolist() == [False] * clip + [True]
    frames = torch.arange(int(motion.clip_start[clip]), int(motion.clip_end[clip]) + 1, device=DEVICE)
    # No ground correction: the base is where the file puts it (resampled); the feet stand on the box
    rows = np.loadtxt(os.path.join(tmp_path, "on_a_box.csv"), delimiter=",", ndmin=2)
    assert abs(float(motion.base_pos[frames[0], 2]) - rows[0, 2]) < 1e-5
    assert torch.all(motion.reference_foot_floor[frames] == height)
    assert torch.all(motion.reference_foot_floor[: frames[0]] == 0.0)
    assert motion.reference_foot_contact[frames].mean() > 0.3

    tracking = TrackingTask(r1.robot, motion, r1.kinematics, r1.observation, 10)
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot), r1.robot, motion, r1.kinematics, r1.observation, DEVICE
    )
    assert not motion.frame_on_terrain[velocity.reset_frames].any()
    robot = dataclasses.replace(
        r1.robot,
        domain_randomization=dataclasses.replace(
            r1.robot.domain_randomization.without_physics_randomization(), push=None
        ),
    )
    terrain = TerrainCfg(stairs=StairsTerrainCfg(num_levels=3))
    num_envs = 4
    environment = MimicEnvironment(
        robot, num_envs, tracking, r1.observation, r1.layout, DEVICE, curriculum=None, randomize=False,
        reset_noise=None, terrain=terrain,
    )  # fmt: skip
    start = torch.tensor([int(motion.clip_start[0]), int(motion.clip_start[clip])] * 2, device=DEVICE)
    environment.reset(torch.ones(num_envs, dtype=torch.bool, device=DEVICE), start)
    environment.simulator.forward()
    scene_origin = torch.tensor(terrain.clip_scene_origins(1)[0], device=DEVICE, dtype=torch.float32)
    tracking_origin = torch.tensor(terrain.tracking_origin(), device=DEVICE)
    origin = environment.terrain_origin
    assert torch.equal(origin[0::2], tracking_origin.expand(2, 3)) and torch.equal(
        origin[1::2], scene_origin.expand(2, 3)
    )
    state = environment.simulator.read_state()
    sensing = environment.terrain_sensing
    # The scene's box is in the height map under the robot; the base stands at its reference height above it
    assert torch.allclose(
        sensing.height_map.height((state.base_pos + origin)[1::2, :2]), torch.tensor(height, device=DEVICE)
    )
    torch.testing.assert_close(state.base_pos[1::2], motion.base_pos[start[1::2]], atol=1e-4, rtol=0)
    torch.testing.assert_close(
        sensing.base_height(state, origin)[1::2], motion.base_pos[start[1::2], 2] - height, atol=1e-4, rtol=0
    )
    # A few steps of the nominal pose: the robot standing on the box does not sink through it
    action = torch.zeros(num_envs, robot.num_joints, device=DEVICE)
    for _ in range(10):
        transition = environment.step(action)
    assert (sensing.base_height(transition.next_state, origin)[1::2] > 0.5).all()


def test_scene_worlds(r1, tmp_path):
    """TerrainCfg.scene_share: the last velocity worlds play the clips on terrain on their scenes, with the clip's
    reference command (for the latent alignment), out of the level curriculum, and end their episode with the clip."""
    height = 0.1
    write_clip_on_a_box(str(tmp_path), r1.robot, height)
    motion = MotionLibrary(r1.robot, r1.kinematics, r1.robot.motion_dir, DEVICE, None, (str(tmp_path),))
    clip = motion.num_clips - 1
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot), r1.robot, motion, r1.kinematics, r1.observation, DEVICE
    )
    assert motion.frame_on_terrain[velocity.scene_reset_frames].all() and len(velocity.scene_reset_frames) > 0
    for prefix, num_frames in ((motion.clip_names[clip][:3], 0), ("no such clip", len(velocity.scene_reset_frames))):
        excluding = VelocityTask(
            VelocityTaskCfg.for_robot(r1.robot, scene_exclude_prefix=prefix), r1.robot, motion, r1.kinematics,
            r1.observation, DEVICE,
        )  # fmt: skip
        assert len(excluding.scene_reset_frames) == num_frames
    robot = dataclasses.replace(
        r1.robot,
        domain_randomization=dataclasses.replace(
            r1.robot.domain_randomization.without_physics_randomization(), push=None
        ),
    )
    terrain = TerrainCfg(stairs=StairsTerrainCfg(num_levels=3), scene_share=0.5)
    num_envs, num_velocity_envs = 8, 4
    environment = MimicEnvironment(
        robot, num_envs, TrackingTask(r1.robot, motion, r1.kinematics, r1.observation, 10), r1.observation,
        r1.layout, DEVICE, curriculum=ResetCurriculum(motion, 0.99, ResetCurriculumCfg(), DEVICE), velocity=velocity,
        num_velocity_envs=num_velocity_envs, randomize=False, reset_noise=None, terrain=terrain,
    )  # fmt: skip
    environment.simulator.forward()
    on_scene = environment.on_scene
    assert on_scene.tolist() == [False] * 6 + [True] * 2
    assert not (environment.terrain_curriculum.managed & on_scene).any() and not environment.on_stairs[on_scene].any()
    frame = environment.frame[on_scene]
    assert (motion.clip_of_frame[frame] == clip).all()
    scene_origin = torch.tensor(terrain.clip_scene_origins(1)[0], device=DEVICE, dtype=torch.float32)
    assert torch.equal(environment.terrain_origin[on_scene], scene_origin.expand(2, 3))
    state = environment.simulator.read_state()
    torch.testing.assert_close(state.base_pos[on_scene], motion.base_pos[frame], atol=1e-4, rtol=0)
    assert torch.equal(environment.command[on_scene], velocity.reference_command[frame])
    assert torch.equal(environment.command_from_reference[on_scene], ~velocity.at_clip_end(frame))
    # Played to the clip end: the episode times out there
    action = torch.zeros(num_envs, robot.num_joints, device=DEVICE)
    remaining = int((motion.clip_end[clip] - frame).max())
    timed_out = torch.zeros(2, dtype=torch.bool, device=DEVICE)
    for _ in range(remaining):
        transition = environment.step(action)
        frame_now = transition.frame[on_scene]
        assert torch.equal(transition.command[on_scene], velocity.reference_command[frame_now])
        timed_out |= transition.done[on_scene] & ~transition.terminated[on_scene]
        environment.end_episodes(transition)
    assert timed_out.all()


def test_narrow_stairs_heading(r1):
    """On a narrow staircase a velocity world starts facing one of the four arms and its commands hold that heading
    (vy 0, wz = gain x heading error within the wz range); on the other terrains the headings stay random."""
    num_envs, num_velocity_envs = 64, 60
    terrain = TerrainCfg(
        stairs=StairsTerrainCfg(num_levels=3, stair_styles=("narrow_open",)),
        stairs_command_range=((0.2, 0.6), (-0.1, 0.1), (-0.3, 0.3)),
    )
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot), r1.robot, r1.motion, r1.kinematics, r1.observation, DEVICE
    )
    robot = dataclasses.replace(
        r1.robot,
        domain_randomization=dataclasses.replace(
            r1.robot.domain_randomization.without_physics_randomization(), push=None
        ),
    )
    environment = MimicEnvironment(
        robot, num_envs, r1.tracking(), r1.observation, r1.layout, DEVICE,
        curriculum=ResetCurriculum(r1.motion, 0.99, ResetCurriculumCfg(), DEVICE), velocity=velocity,
        num_velocity_envs=num_velocity_envs, randomize=False, reset_noise=None, terrain=terrain,
    )  # fmt: skip
    environment.simulator.forward()

    def check(state):
        rot = state.base_rot
        heading = torch.atan2(rot[:, 1, 0] - rot[:, 0, 1], rot[:, 0, 0] + rot[:, 1, 1])
        narrow = environment.on_arms()
        assert narrow.any() and torch.equal(narrow, environment.on_stairs)
        error = environment.target_heading - heading
        error = torch.atan2(torch.sin(error), torch.cos(error))
        command = environment.command[narrow]
        assert (command[:, 1] == 0).all()
        torch.testing.assert_close(command[:, 2], error[narrow].clamp(-0.3, 0.3))
        vx = command[:, 0]
        assert ((vx == 0) | ((vx >= 0.2) & (vx <= 0.6))).all()  # 0: the standing commands
        return heading, error, narrow

    heading, error, narrow = check(environment.simulator.read_state())
    assert (error[narrow].abs() <= 0.15 + 1e-5).all()
    axis = environment.target_heading[narrow] / (math.pi / 2)
    torch.testing.assert_close(axis, axis.round())
    action = torch.zeros(num_envs, robot.num_joints, device=DEVICE)
    for _ in range(3):
        transition = environment.step(action)
    check(transition.next_state)
    # A tracking-only environment on the same terrain (evaluation, probe) resets and steps
    tracking_only = MimicEnvironment(
        robot, 4, r1.tracking(), r1.observation, r1.layout, DEVICE, curriculum=None, randomize=False,
        reset_noise=None, terrain=terrain,
    )  # fmt: skip
    tracking_only.reset(torch.ones(4, dtype=torch.bool, device=DEVICE), r1.motion.clip_start[:4])
    tracking_only.step(torch.zeros(4, robot.num_joints, device=DEVICE))


def test_riser_clearance(r1):
    """A foot moving towards a riser pays relu(riser top + margin - lowest sole point) x its speed; nothing for a foot
    above it, moving away, slow, or on flat ground."""
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, riser_clearance_weight=-10.0), r1.robot, r1.motion, r1.kinematics,
        r1.observation, DEVICE,
    )  # fmt: skip
    # Height map: 10 cm high from x = 0.3 m (a riser across the x axis)
    num = round(4 / RESOLUTION)
    x = -2 + (torch.arange(num) + 0.5) * RESOLUTION
    heights = torch.where(x >= 0.3, 0.1, 0.0)[:, None].expand(num, num).contiguous()
    velocity.set_height_map(HeightMap(heights.to(DEVICE), (-2.0, -2.0), RESOLUTION, -5.0))
    bodies = r1.kinematics.forward(r1.motion.reference_state(torch.zeros(5, dtype=torch.long, device=DEVICE)))
    feet = velocity.feet
    pos, rot, lin_vel = bodies.pos.clone(), bodies.rot.clone(), bodies.lin_vel.clone()
    rot[:, feet] = torch.eye(3, device=DEVICE)
    # Feet flat on the ground at x = 0 (sole at z = 0), 0.5 m/s forward; world 1: lifted 0.2 m; world 2: moving back;
    # world 3: slow (0.1 m/s)
    pos[:, feet] = torch.tensor([[0.0, 0.1, r1.robot.foot_flat_height], [0.0, -0.1, r1.robot.foot_flat_height]],
                                device=DEVICE)  # fmt: skip
    pos[1, feet, 2] += 0.2
    lin_vel[:, feet] = torch.tensor([0.5, 0.0, 0.0], device=DEVICE)
    lin_vel[2, feet, 0] = -0.5
    lin_vel[3, feet, 0] = 0.1
    moved = bodies._replace(pos=pos, rot=rot, lin_vel=lin_vel)
    origin = torch.zeros(5, 3, device=DEVICE)
    origin[4, 0] = -1.0  # world 4: the whole robot 1 m before the riser (out of the look-ahead)
    penalty = velocity.riser_clearance(moved, origin)
    expected = 2 * (0.1 + 0.05) * 0.5  # two feet, sole at 0 under the riser top + margin, at 0.5 m/s
    torch.testing.assert_close(penalty, torch.tensor([expected, 0, 0, 0, 0], device=DEVICE), atol=2e-3, rtol=0)


def test_sole_penetration(r1):
    """Sole points inside a step pay their depth, the shorter way out: back to the riser face or up to the step top;
    nothing for a sole above the terrain or on flat ground."""
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, sole_penetration_weight=-10.0), r1.robot, r1.motion, r1.kinematics,
        r1.observation, DEVICE,
    )  # fmt: skip
    # Height map: 10 cm high from x = 0.3 m (a riser across the x axis)
    num = round(4 / RESOLUTION)
    x = -2 + (torch.arange(num) + 0.5) * RESOLUTION
    heights = torch.where(x >= 0.3, 0.1, 0.0)[:, None].expand(num, num).contiguous()
    velocity.set_height_map(HeightMap(heights.to(DEVICE), (-2.0, -2.0), RESOLUTION, -5.0))
    bodies = r1.kinematics.forward(r1.motion.reference_state(torch.zeros(4, dtype=torch.long, device=DEVICE)))
    feet = velocity.feet
    pos, rot = bodies.pos.clone(), bodies.rot.clone()
    rot[:, feet] = torch.eye(3, device=DEVICE)
    toe_x = r1.robot.sole_extent[0][1]
    # World 0: feet flat (sole at z = 0) with the toe row 3 cm into the riser (the next sole row is outside);
    # world 1: same, lifted 0.2 m; world 2: on flat ground at x = 0; world 3: toe row 3 cm in, 1 cm below the top
    foot_x = 0.33 - toe_x
    pos[:, feet] = torch.tensor([[foot_x, 0.1, r1.robot.foot_flat_height], [foot_x, -0.1, r1.robot.foot_flat_height]],
                                device=DEVICE)  # fmt: skip
    pos[1, feet, 2] += 0.2
    pos[2, feet, 0] = 0.0
    pos[3, feet, 2] += 0.09
    moved = bodies._replace(pos=pos, rot=rot)
    origin = torch.zeros(4, 3, device=DEVICE)
    penetration = velocity.sole_penetration(moved, origin)
    # 2 feet x 3 toe points: 3 cm back to the face (world 0), 1 cm up to the top (world 3)
    expected = torch.tensor([6 * 0.03, 0.0, 0.0, 6 * 0.01], device=DEVICE)
    torch.testing.assert_close(penetration, expected, atol=2e-3, rtol=0)
    # Gradient: world 0 gets out backwards (d/dx > 0, d/dz = 0), world 3 upwards (d/dz < 0)
    pos.requires_grad_(True)
    velocity.sole_penetration(bodies._replace(pos=pos, rot=rot), origin).sum().backward()
    gradient = pos.grad[:, feet]  # (4, 2 feet, 3)
    assert (gradient[0, :, 0] > 0).all() and (gradient[0, :, 2] == 0).all()
    assert (gradient[3, :, 2] < 0).all() and (gradient[3, :, 0] == 0).all()


def test_sole_penetration_margin(r1):
    """With a margin, the steps are enlarged in front of their risers (not above their tops): a toe within the margin
    of a riser pays the margin minus its distance (or the climb over the top, if shorter); a toe inside pays margin +
    depth; nothing above the step or farther than the margin."""
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, sole_penetration_weight=-10.0, sole_penetration_margin=0.03), r1.robot,
        r1.motion, r1.kinematics, r1.observation, DEVICE,
    )  # fmt: skip
    num = round(4 / RESOLUTION)
    x = -2 + (torch.arange(num) + 0.5) * RESOLUTION
    heights = torch.where(x >= 0.3, 0.1, 0.0)[:, None].expand(num, num).contiguous()
    velocity.set_height_map(HeightMap(heights.to(DEVICE), (-2.0, -2.0), RESOLUTION, -5.0))
    bodies = r1.kinematics.forward(r1.motion.reference_state(torch.zeros(4, dtype=torch.long, device=DEVICE)))
    feet = velocity.feet
    pos, rot = bodies.pos.clone(), bodies.rot.clone()
    rot[:, feet] = torch.eye(3, device=DEVICE)
    toe_x = r1.robot.sole_extent[0][1]
    # Toe row x: world 0 1 cm before the riser (sole on the ground); world 1 same, sole 11 cm up (above the top);
    # world 2 3 cm inside; world 3 5 cm before (out of the margin)
    toe = torch.tensor([0.29, 0.29, 0.33, 0.25], device=DEVICE)
    flat = r1.robot.foot_flat_height
    for foot, y in zip(feet.tolist(), (0.1, -0.1), strict=True):
        pos[:, foot, 0] = toe - toe_x
        pos[:, foot, 1] = y
        pos[:, foot, 2] = flat
    pos[1, feet, 2] += 0.11
    origin = torch.zeros(4, 3, device=DEVICE)
    pos.requires_grad_(True)
    penetration = velocity.sole_penetration(bodies._replace(pos=pos, rot=rot), origin)
    # 2 feet x 3 toe points: 3 - 1 cm (world 0), 3 + 3 cm (world 2); sample spacing 5 mm
    expected = torch.tensor([6 * 0.02, 0.0, 6 * 0.06, 0.0], device=DEVICE)
    torch.testing.assert_close(penetration.detach(), expected, atol=6 * 0.006, rtol=0)
    penetration.sum().backward()
    assert (pos.grad[0, feet, 0] > 0).all()  # out of the margin: back


def test_sole_penetration_on_slope(r1):
    """A foot lying on a slope, up or down, pays nothing, whatever the margin; without the slope mark it would."""
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot, sole_penetration_weight=-10.0, sole_penetration_margin=0.03), r1.robot,
        r1.motion, r1.kinematics, r1.observation, DEVICE,
    )  # fmt: skip
    num, angle = round(4 / RESOLUTION), math.radians(20)
    x = -2 + (torch.arange(num) + 0.5) * RESOLUTION
    heights = (math.tan(angle) * x)[:, None].expand(num, num).contiguous().to(DEVICE)
    bodies = r1.kinematics.forward(r1.motion.reference_state(torch.zeros(2, dtype=torch.long, device=DEVICE)))
    pos, rot = bodies.pos.clone(), bodies.rot.clone()
    cos, sin = math.cos(angle), math.sin(angle)
    uphill = torch.tensor([[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]], device=DEVICE)
    downhill = uphill @ torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=DEVICE))
    flat = r1.robot.foot_flat_height
    for foot, side in zip(velocity.feet.tolist(), (0.1, -0.1), strict=True):
        rot[0, foot], rot[1, foot] = uphill, downhill
        pos[:, foot] = torch.tensor([-sin * flat, side, cos * flat], device=DEVICE)  # the sole on the plane
    origin = torch.zeros(2, 3, device=DEVICE)
    bodies = bodies._replace(pos=pos, rot=rot)
    velocity.set_height_map(HeightMap(heights, (-2.0, -2.0), RESOLUTION, -5.0, torch.ones_like(heights).bool()))
    assert (velocity.sole_penetration(bodies, origin) == 0).all()
    velocity.set_height_map(HeightMap(heights, (-2.0, -2.0), RESOLUTION, -5.0))
    assert velocity.sole_penetration(bodies, origin)[0] > 0.1


def test_bridge_worlds(r1):
    """The worlds of the bridges and of the slopes down start facing an arm and hold its heading, the bridge ones near
    the center line; the other obstacles keep random headings."""
    num_envs, num_velocity_envs = 128, 120
    terrain = TerrainCfg(
        stairs=StairsTerrainCfg(
            num_levels=3, obstacles=("crate", "slope_up", "slope_down", "bridge"),
            obstacle_size_ranges=((0.05, 0.3), (3.0, 20.0), (3.0, 20.0), (1.2, 0.5)), obstacle_share=0.8,
        ),
        stairs_command_range=((0.2, 0.6), (-0.1, 0.1), (-0.3, 0.3)), free_command_share=0.5,
    )  # fmt: skip
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot), r1.robot, r1.motion, r1.kinematics, r1.observation, DEVICE
    )
    environment = MimicEnvironment(
        r1.robot, num_envs, r1.tracking(), r1.observation, r1.layout, DEVICE,
        curriculum=ResetCurriculum(r1.motion, 0.99, ResetCurriculumCfg(), DEVICE), velocity=velocity,
        num_velocity_envs=num_velocity_envs, randomize=False, reset_noise=None, terrain=terrain,
    )  # fmt: skip
    environment.simulator.forward()
    terrain_type, on_arms = environment.terrain_curriculum.terrain_type, environment.on_arms()
    assert torch.equal(on_arms, terrain_type >= 5) and on_arms.any()
    state = environment.simulator.read_state()
    rot = state.base_rot
    heading = torch.atan2(rot[:, 1, 0] - rot[:, 0, 1], rot[:, 0, 0] + rot[:, 1, 1])
    axis = environment.target_heading
    error = torch.atan2(torch.sin(axis - heading), torch.cos(axis - heading))
    assert (error[on_arms].abs() <= 0.15 + 1e-5).all() and (error[terrain_type == 4].abs() > 0.2).any()
    assert (environment.command[on_arms, 1] == 0).all()
    across = -torch.sin(axis) * state.base_pos[:, 0] + torch.cos(axis) * state.base_pos[:, 1]
    bridge = terrain_type == 6
    assert (across[bridge].abs() <= 0.1 + 1e-5).all() and (across[terrain_type == 5].abs() > 0.1).any()


def test_free_commands(r1):
    """TerrainCfg.free_command_share: some episodes of the stair and obstacle worlds end up with commands in every
    direction (or stop), the others keep stairs_command_range; a free episode leaves the world's level as it is."""
    num_envs, num_velocity_envs = 128, 120
    low, high = torch.tensor([0.2, -0.1, -0.3], device=DEVICE), torch.tensor([0.6, 0.1, 0.3], device=DEVICE)
    terrain = TerrainCfg(
        stairs=StairsTerrainCfg(
            num_levels=3, obstacles=("crate", "gap"), obstacle_size_ranges=((0.05, 0.3), (0.05, 0.3)),
            obstacle_share=0.5,
        ),
        stairs_command_range=((0.2, 0.6), (-0.1, 0.1), (-0.3, 0.3)), free_command_share=0.5,
    )  # fmt: skip
    velocity = VelocityTask(
        VelocityTaskCfg.for_robot(r1.robot), r1.robot, r1.motion, r1.kinematics, r1.observation, DEVICE
    )
    environment = MimicEnvironment(
        r1.robot, num_envs, r1.tracking(), r1.observation, r1.layout, DEVICE,
        curriculum=ResetCurriculum(r1.motion, 0.99, ResetCurriculumCfg(), DEVICE), velocity=velocity,
        num_velocity_envs=num_velocity_envs, randomize=False, reset_noise=None, terrain=terrain,
    )  # fmt: skip
    environment.simulator.forward()
    curriculum, on_stairs = environment.terrain_curriculum, environment.on_stairs
    assert (curriculum.terrain_type >= 3).any() and on_stairs[curriculum.terrain_type >= 3].all()
    assert not environment.free_episode.any()  # none in the first episodes
    action = torch.zeros(num_envs, r1.robot.num_joints, device=DEVICE)

    def in_range(command, low, high):
        return ((command >= low) & (command <= high)).all(-1) | (command == 0).all(-1)

    def end_all():
        """End every episode by time out, every world having crossed."""
        environment.episode_step.fill_(environment.max_episode_steps - 1)
        transition = environment.step(action)
        environment.progress.max_extent.fill_(10.0)
        before, was_free = curriculum.level.clone(), environment.free_episode.clone()
        environment.end_episodes(transition)
        return before, was_free

    end_all()
    free = environment.free_episode.clone()
    assert not free[~on_stairs].any() and 0.3 < free[on_stairs].float().mean() < 0.7
    started = environment.free_started.clone()
    assert not started[~free].any() and started.any() and (free & ~started).any()
    assert in_range(environment.command[on_stairs & ~started], low, high).all()
    walking = free & ~started  # 2 to 5 s onto the obstacle first
    assert ((environment.command_timer[walking] >= 100) & (environment.command_timer[walking] <= 250)).all()
    assert (environment.command_timer[started] == terrain.free_command_steps).all()
    environment.command_timer.fill_(1)  # redraw: every free episode is free from now on
    environment.step(action)
    assert torch.equal(environment.free_started, free)
    free_low, free_high = environment.free_command_range
    assert in_range(environment.command[free], free_low, free_high).all()
    assert (environment.command[free, 0] < 0).any() and (environment.command[free] == 0).all(-1).any()
    assert in_range(environment.command[on_stairs & ~free], low, high).all()
    before, was_free = end_all()
    assert torch.equal(curriculum.level[was_free], before[was_free])
    below_last = on_stairs & ~was_free & (before < 2)
    assert (curriculum.level[below_last] == before[below_last] + 1).all()
