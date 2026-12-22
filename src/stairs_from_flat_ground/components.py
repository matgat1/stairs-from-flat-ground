"""Everything a run is made of, built from its config: robot, reference motions, tasks, networks.

Shared by the training and by the evaluation / export tools, so a policy is always rebuilt with the inputs it was
trained with.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch

from stairs_from_flat_ground.config import TrainCfg
from stairs_from_flat_ground.core.kinematics import Kinematics
from stairs_from_flat_ground.core.sim_context import SimContextLayout
from stairs_from_flat_ground.models.critic import Critic
from stairs_from_flat_ground.models.policy import Policy, ReferenceSkip
from stairs_from_flat_ground.models.world_model import WorldModel
from stairs_from_flat_ground.motion.library import CONTROL_DT, MotionLibrary
from stairs_from_flat_ground.robots import make_robot
from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.sim.terrain import TerrainCfg
from stairs_from_flat_ground.tasks.observation import ProprioceptiveObservation
from stairs_from_flat_ground.tasks.tracking import TrackingTask
from stairs_from_flat_ground.tasks.velocity import VelocityTask, VelocityTaskCfg


def build_robot(cfg: TrainCfg) -> RobotCfg:
    """The robot of ``cfg.robot`` with ``cfg.robot_overrides`` applied."""
    overrides = cfg.robot_overrides
    robot_class_fields = {}
    if overrides.self_collision is not None:
        robot_class_fields["self_collision"] = overrides.self_collision
    robot = make_robot(cfg.robot, **robot_class_fields)

    randomization = robot.domain_randomization
    if not overrides.randomize_physics:
        randomization = randomization.without_physics_randomization()
    # Applied after the physics switch, so an explicit CoM range is kept without the other physical terms.
    if overrides.torso_com_range is not None:
        randomization = dataclasses.replace(
            randomization, torso_com_range=tuple((-half, half) for half in overrides.torso_com_range)
        )
    if overrides.joint_offset is not None:
        randomization = dataclasses.replace(randomization, joint_offset=overrides.joint_offset)
    if not overrides.push:
        randomization = dataclasses.replace(randomization, push=None)
    return dataclasses.replace(robot, domain_randomization=randomization)


def autocast_dtype() -> torch.dtype:
    """Mixed precision of the MLPs (rotations, kinematics and rewards stay fp32)."""
    return torch.bfloat16


@dataclass
class Components:
    cfg: TrainCfg
    robot: RobotCfg
    kinematics: Kinematics
    motion: MotionLibrary
    layout: SimContextLayout
    observation: ProprioceptiveObservation
    tracking: TrackingTask
    velocity: VelocityTask | None
    policy: Policy

    def tracking_terrain(self) -> TerrainCfg | None:
        """Terrain of a tracking-only environment (evaluation, probe): needed by the clips on terrain, played on their
        scenes, and by a decoder with a height scan. None: flat ground."""
        needs_terrain = self.policy.decoder_scan or bool(self.motion.clip_on_terrain.any())
        return self.cfg.terrain if needs_terrain else None


def build_components(
    cfg: TrainCfg, motion_dir: str | None = None, robot: RobotCfg | None = None, motion_files: list[str] | None = None
) -> Components:
    """``motion_dir`` / ``robot``: evaluate on other clips / in another simulation model than the run's;
    ``motion_files``: these clips only."""
    device = cfg.device
    robot = robot or build_robot(cfg)
    kinematics = Kinematics(robot.mjcf_path, robot.joint_names, robot.tracked_bodies, device)
    motion = MotionLibrary(
        robot,
        kinematics,
        motion_dir or cfg.motion_dir,
        device,
        motion_files,
        # Evaluation on other clips (motion_dir / motion_files given): those clips only
        cfg.extra_motion_dirs if motion_dir is None and motion_files is None else (),
    )
    layout = SimContextLayout(robot.domain_randomization, robot.num_joints, device)
    observation = ProprioceptiveObservation(
        torch.tensor(robot.default_joint_pos_list, device=device), layout, robot.joint_vel_noise
    )
    tracking = TrackingTask(
        robot,
        motion,
        kinematics,
        observation,
        cfg.policy.goal_frames,
        reward=cfg.tracking_reward,
        contact_reward_weight=cfg.contact_reward_weight,
        goal_stride=cfg.policy.goal_stride,
        goal_base_position_error=cfg.policy.goal_base_position_error,
    )
    velocity = None
    if cfg.num_velocity_envs > 0:
        # Every field the run's config shares with the task's (None: the robot's value or the task's default)
        shared = {field.name for field in dataclasses.fields(VelocityTaskCfg)} & vars(cfg.velocity).keys()
        velocity_cfg = VelocityTaskCfg.for_robot(robot, **{name: getattr(cfg.velocity, name) for name in shared})
        velocity = VelocityTask(velocity_cfg, robot, motion, kinematics, observation, device)
    policy = Policy(
        observation.dim,
        tracking.goal_dim,
        robot.num_joints,
        history_length=cfg.policy.history_length,
        encoder_hidden=cfg.policy.encoder_hidden,
        decoder_hidden=cfg.policy.decoder_hidden,
        reference_skip=(
            ReferenceSkip(tuple(robot.default_joint_pos_list), tuple(robot.action_scale_list))
            if cfg.policy.reference_skip
            else None
        ),
        velocity_encoder_hidden=cfg.policy.velocity_encoder_hidden if velocity is not None else None,
        command_scale=velocity.cfg.command_scale if velocity is not None else None,
        autocast_dtype=autocast_dtype(),
        scan_dim=scan_dim(cfg),
        decoder_scan=cfg.policy.decoder_scan,
    ).to(device)
    return Components(cfg, robot, kinematics, motion, layout, observation, tracking, velocity, policy)


def scan_dim(cfg: TrainCfg) -> int:
    """Size of the height scan of the world model, the velocity encoder (and the decoder with
    ``policy.decoder_scan``) and the velocity critic (0: flat ground)."""
    return cfg.terrain.height_scan.dim if cfg.use_terrain else 0


def build_world_model(components: Components) -> WorldModel:
    cfg, robot = components.cfg, components.robot
    return WorldModel(
        robot.num_joints,
        components.layout.dim,
        use_previous_action=robot.has_action_delay,
        hidden=cfg.world_model.hidden,
        control_dt=CONTROL_DT,
        autocast_dtype=autocast_dtype(),
        scan_dim=scan_dim(cfg),
    ).to(cfg.device)


def build_critics(components: Components) -> tuple[Critic, Critic | None]:
    """The tracking critic and the velocity critic (None without velocity worlds)."""
    device, layout = components.cfg.device, components.layout
    critic = Critic(components.tracking.critic_dim(layout.dim), autocast_dtype()).to(device)
    velocity_critic = None
    if components.velocity is not None:
        input_dim = VelocityTask.critic_dim(components.robot.num_joints, layout.dim, scan_dim(components.cfg))
        velocity_critic = Critic(input_dim, autocast_dtype()).to(device)
    return critic, velocity_critic
