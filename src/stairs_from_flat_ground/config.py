"""Configuration of a training run (tyro: every field is a command-line option) and its presets.

``python scripts/train.py stairs --seed 1`` starts from the ``stairs`` preset (the paper's method) and overrides one
field. The resolved config is saved as ``config.yaml`` in the run directory and reloaded by the evaluation and export
tools.
"""

from __future__ import annotations

import dataclasses
import os
import types
import typing
from dataclasses import dataclass
from typing import Literal

import yaml

from stairs_from_flat_ground.algo.evaluation_probe import EvaluationProbeCfg
from stairs_from_flat_ground.algo.policy_trainer import PolicyTrainingCfg
from stairs_from_flat_ground.algo.reset_curriculum import ResetCurriculumCfg
from stairs_from_flat_ground.paths import DATA_DIR
from stairs_from_flat_ground.sim.terrain import StairsTerrainCfg, TerrainCfg
from stairs_from_flat_ground.tasks.height_scan import ScanNoiseCfg
from stairs_from_flat_ground.tasks.tracking import TrackingRewardCfg

RobotName = Literal["r1"]


@dataclass(frozen=True)
class RobotOverrides:
    """Changes to the robot's own configuration (robots/<robot>), checked against the robot in ``build_robot``."""

    push: bool = True
    """Root velocity pushes of the robot's domain randomization."""
    randomize_physics: bool = True
    """False: no randomization of the physical model (friction 1, no torso CoM / mass, PD gain, joint friction or
    damping randomization); encoder offsets, command delay and pushes are kept, and ``torso_com_range`` if given."""
    torso_com_range: tuple[float, float, float] | None = None
    """Half-ranges (x, y, z) of the torso CoM randomization [m]; None: the robot's (0 with randomize_physics False)."""
    joint_offset: float | None = None
    """Half-range of the encoder offset of every joint, drawn per episode [rad]; None: the robot's (0.01)."""
    self_collision: bool | None = None
    """None: the robot's default (on for the R1)."""


@dataclass(frozen=True)
class WorldModelCfg:
    hidden: tuple[int, ...] = (1024, 1024, 1024)
    """Hidden layer widths of the world-model MLP (LayerNorm + SiLU)."""
    batch_size: int = 2048
    """Replay windows per world-model update."""
    window: int = 8
    """Steps of each open-loop training rollout."""
    updates_per_iteration: int = 5
    """World-model gradient steps per training iteration (one policy update per iteration)."""
    mirror_fraction: float = 0.5
    """Share of the training windows replaced by their left-right mirror image."""


@dataclass(frozen=True)
class PolicyCfg:
    encoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    """Hidden layer widths of the tracking goal encoder (ELU)."""
    decoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    """Hidden layer widths of the shared decoder (ELU)."""
    velocity_encoder_hidden: tuple[int, ...] = (256, 256)
    """Hidden layer widths of the velocity encoder (velocity task only)."""
    history_length: int = 10
    """Observations the decoder sees (newest last)."""
    goal_frames: int = 10
    """Future reference frames of the tracking goal."""
    goal_stride: int = 1
    """Frames between two goal frames: frames + 1, + 1 + stride, ... (1: the next goal_frames frames, 0.18 s ahead;
    SuperMimic: 5, ~0.9 s ahead)."""
    goal_base_position_error: bool = False
    """The tracking goal ends with the base position error to the current reference frame (x y z in the robot's heading
    frame, ``TrackingTask.policy_goal``): the policy sees its drift from the reference (its goal is otherwise relative
    to the reference). A deployed tracking policy then needs the robot's position in the reference's frame."""
    decoder_scan: bool = False
    """The shared decoder also reads the (noisy) height scan, in the tracking and the velocity task (use_terrain).
    False: only the velocity encoder does, a tracking policy knows the terrain through its reference only."""
    reference_skip: bool = True
    """The decoder learns a correction to tracking the next reference pose (tracking only: off with velocity worlds)."""
    action_noise: float = 0.1
    """Exploration noise of the collection actions (standard deviation)."""
    adam_beta1: float = 0.9
    """Adam beta1 of the policy (beta2 0.95)."""


@dataclass(frozen=True)
class LearningRateCfg:
    base: float = 4e-4
    """Learning rate of the world model and the critics; the policy's starts at policy_multiplier x it."""
    decay_iterations: int = 250_000
    """Cosine decay of every learning rate to 3 % over this many iterations."""
    policy_multiplier: float = 4.0
    """The policy learning rate starts at this multiple of the base one..."""
    trigger_return: float = 0.75
    """... until the training return reaches this (0: never) ..."""
    trigger_deadline: int = 1400
    """... or this iteration comes (0: no deadline); then it ramps to 1 x ..."""
    ramp_iterations: int = 300
    """... over this many iterations."""


@dataclass(frozen=True)
class VelocityCfg:
    """Velocity task (with ``num_velocity_envs`` > 0). None: the robot's value."""

    command_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    """Ranges of the random commands: (vx, vy) [m/s] in the heading frame, wz [rad/s]."""
    forward_ramp: tuple[float, int] | None = None
    """(start [m/s], iterations): curriculum on the forward limit of the random commands, linear from start at
    iteration 0 to the upper vx bound of command_range at this iteration (reference commands and the encoder's command
    normalization unchanged). None: off, the full range from the start."""
    reference_probability: float = 0.5
    """Share of the commands taken from the reference clip (its mean base velocity around the frame); the others are
    random, drawn in command_range."""
    stand_probability: float = 0.1
    """Share of the random commands that are zero (standing)."""
    resample_steps: int = 250
    """Control steps between two command draws (5 s)."""
    swing_clearance_weight: float = 0.0
    """Penalty on a foot moving horizontally below swing_clearance_height: relu(h* - h)^2 |v_xy| (0: off)."""
    swing_clearance_height: float | None = None
    """Target swing height h* of the foot origin above flat standing [m]."""
    foot_slip_weight: float = 0.0
    """Penalty on horizontal foot motion within ~1 cm of the ground: |v_xy|^2 (0: off)."""
    progress_weight: float = 0.0
    """Weight (<= 0) of the relative progress deficit: share of the commanded planar speed missing, clamped to 1
    (standing still under a command costs the same at any speed; against refusing the stairs). 0: off."""
    overspeed_weight: float = 0.0
    """Weight (<= 0) of the relative overspeed: share of the commanded planar speed in excess, clamped to 1. Equal to
    progress_weight: symmetric penalty. 0: off."""
    riser_clearance_weight: float = 0.0
    """Weight (<= 0) of the riser clearance (use_terrain): a foot moving towards a riser keeps its sole
    riser_clearance_margin above the riser top, relu(top + margin - lowest sole point) x foot speed. 0: off."""
    riser_clearance_margin: float = 0.05
    sole_penetration_weight: float = 0.0
    """Weight (<= 0) of the sole penetration (use_terrain): depth of the sole points inside the steps enlarged by
    sole_penetration_margin in front of their risers, the shorter way out (up, or back), summed over the sole points.
    0: off."""
    sole_penetration_margin: float = 0.0
    """Distance the sole must keep from a riser face below its top [m]; 0: the steps themselves."""
    reset_on_ground: bool = True
    """Velocity resets start with a foot on the ground: frames in flight (jumps, skips) excluded, the others lowered so
    that the lowest sole point touches the ground (``VelocityTaskCfg.reset_on_ground``). False: the reference height
    as is."""
    scene_exclude_prefix: str = ""
    """Clips on terrain whose name starts with this are never played by the velocity worlds of ``terrain.scene_share``
    (e.g. "climb": climbing with the hands and knees is a fall for the velocity task); the tracking worlds still play
    them. Empty: every clip on terrain."""
    fall_height: float | None = None
    """Training: base height above the terrain below which a velocity episode ends as a fall [m]; None: the robot's. The
    reset frames and the stair evaluations keep the robot's value."""
    fall_tilt: float | None = None
    """Training: tilt beyond which a velocity episode ends as a fall, 1 - (z of the base z axis); None: 0.7 (~72 deg),
    1: 90 deg. The reset frames and the stair evaluations keep 0.7."""
    batch_size: int | None = None
    """Velocity rollouts per policy update; None: the tracking batch size."""


@dataclass(frozen=True)
class TrainCfg:
    name: str = "run"
    """Run directory: logs/<YYYY-MM-DD_HHMM>_<name>/."""
    robot: RobotName = "r1"
    """Robot and simulation model (robots/<robot>)."""
    robot_overrides: RobotOverrides = RobotOverrides()
    """Changes to the robot's own configuration."""
    motion_dir: str | None = None
    """Reference clips; None: the robot's."""
    extra_motion_dirs: tuple[str, ...] = ()
    """More clip directories, loaded after motion_dir (clips on terrain need use_terrain)."""
    num_envs: int = 4096
    """Simulated worlds (tracking + velocity)."""
    num_velocity_envs: int = 0
    """The last worlds follow velocity commands (0: tracking only)."""
    use_terrain: bool = False
    """The velocity worlds walk on stair terrains (settings in ``terrain``): the world model and the velocity critic see
    the exact height scan, the velocity encoder the deployed one; the tracking worlds stay on flat ground."""
    terrain: TerrainCfg = TerrainCfg()
    """Stair terrains, their curriculum and the height scan (with use_terrain)."""
    iterations: int = 3500
    """Training iterations (each: collection steps, world-model updates, one policy update)."""
    buffer_steps: int = 1000
    """Control steps kept per world in the replay buffer."""
    update_to_data_ratio: float = 0.4
    """Policy / world-model update rounds per collection step (2.5 collection steps per iteration)."""
    warmup_steps: int = 64
    """Collection steps before the first update."""
    max_episode_steps: int = 500
    """Episode length limit (10 s); tracking episodes also end at the clip end."""
    reset_curriculum: ResetCurriculumCfg = ResetCurriculumCfg()
    """Where the tracking episodes start (return-based bins, failures)."""
    contact_reward_weight: float = 0.25
    """InstantTrack contact term of the imagined tracking reward."""
    tracking_reward: TrackingRewardCfg = TrackingRewardCfg()
    """Tracking reward and termination (training, simulator labels and evaluation)."""
    world_model: WorldModelCfg = WorldModelCfg()
    """World-model network and fitting."""
    policy: PolicyCfg = PolicyCfg()
    """Policy networks and inputs."""
    policy_training: PolicyTrainingCfg = PolicyTrainingCfg()
    """Policy and critic updates through imagination."""
    learning_rate: LearningRateCfg = LearningRateCfg()
    """Learning-rate schedule of every network."""
    evaluation_probe: EvaluationProbeCfg = EvaluationProbeCfg()
    """Periodic sweeps of the clips that steer the resets to failures."""
    velocity: VelocityCfg = VelocityCfg()
    """Velocity task settings (with num_velocity_envs > 0)."""
    seed: int = 0
    log_every: int = 50
    """Iterations between two log lines (train_log.csv, TensorBoard)."""
    checkpoint_every: int = 500
    """Iterations between two policy checkpoints (ckpt_<iteration>.pt)."""
    max_hours: float | None = None
    """Wall-clock budget: stop (with a checkpoint) when reached."""
    resume: str | None = None
    """last.pt of a run to continue (in its own run directory)."""
    tensorboard: bool = True
    """Write TensorBoard events in the run directory."""
    device: str = "cuda:0"

    def __post_init__(self):
        assert 0 <= self.num_velocity_envs < self.num_envs, "the tracking worlds also train the decoder"
        assert not (self.num_velocity_envs > 0 and self.policy.reference_skip), (
            "the velocity task excludes the reference skip (a command has no reference pose to skip to)"
        )
        assert self.use_terrain or not self.policy.decoder_scan, "policy.decoder_scan: needs use_terrain"
        if self.use_terrain:
            assert self.num_velocity_envs > 0, "use_terrain: the terrain is under the velocity worlds"
            assert self.velocity.swing_clearance_weight == 0 and self.velocity.foot_slip_weight == 0, (
                "use_terrain: the velocity foot terms measure heights above flat ground"
            )
        else:
            assert self.velocity.riser_clearance_weight == 0, "riser clearance: needs use_terrain"
            assert self.velocity.sole_penetration_weight == 0, "sole penetration: needs use_terrain"


def motion_set_dir(subset: str) -> str:
    """A subset of the paper's motion set, data/r1_motions/<subset> (see data/README.md)."""
    return os.path.join(DATA_DIR, "r1_motions", subset)


STAIRS = TrainCfg(
    name="r1_stairs",
    motion_dir=motion_set_dir("flat"),
    extra_motion_dirs=(motion_set_dir("stairs"), motion_set_dir("obstacles"), motion_set_dir("stairs_back_side")),
    num_envs=3584,
    num_velocity_envs=1792,
    use_terrain=True,
    terrain=TerrainCfg(
        stairs=StairsTerrainCfg(
            step_height_range=(0.02, 0.22),
            tread_jitter=0.3,
            stair_styles=("open", "narrow_open"),
            obstacles=("crate", "blocks", "bar", "gap"),
            obstacle_size_ranges=((0.05, 0.35), (0.05, 0.35), (0.03, 0.2), (0.05, 0.35)),
            obstacle_share=0.35,
            outer_border=40.0,
            initial_max_level=3,
            height_resolution=0.02,
            min_box_thickness=0.3,
        ),
        scan_noise=ScanNoiseCfg(position=(0.02, 0.02, 0.02), yaw=0.05, cell=0.01, max_delay_steps=0),
        stairs_command_range=((0.2, 0.6), (-0.1, 0.1), (-0.3, 0.3)),
        free_command_share=0.5,
        scene_share=0.25,
        clip_spacing=4.5,
    ),
    iterations=7000,
    policy=PolicyCfg(reference_skip=False),
    policy_training=PolicyTrainingCfg(latent_alignment_weight=0.1),
    evaluation_probe=EvaluationProbeCfg(every=125),
    velocity=VelocityCfg(progress_weight=-2.0, sole_penetration_weight=-10.0, sole_penetration_margin=0.03),
)
"""The paper's method: half of the worlds track the clips (flat, stairs, obstacles), the other half follow velocity
commands on the terrain curriculum with a height scan; the decoder is trained by the tracking task only."""

PRESETS: dict[str, tuple[str, TrainCfg]] = {
    "stairs": ("the paper's method: tracking + velocity commands on terrains", STAIRS),
    "flat": (
        "tracking + velocity commands on flat ground (no terrain, no height scan)",
        TrainCfg(num_velocity_envs=2048, policy=PolicyCfg(reference_skip=False)),
    ),
}


# ---------------------------------------------------------------------------------------------------- YAML
def save_config(cfg, path: str):
    """Any config dataclass as YAML (``load_dataclass`` reads it back)."""
    with open(path, "w") as file:
        yaml.safe_dump(_to_plain(dataclasses.asdict(cfg)), file, sort_keys=False)


def load_config(path: str) -> TrainCfg:
    """The ``TrainCfg`` saved by ``save_config`` (a missing field takes its default)."""
    with open(path) as file:
        return _from_plain(TrainCfg, yaml.safe_load(file))


def _to_plain(value):
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value


def _from_plain(annotation, value):
    """Rebuild a value of type ``annotation`` (dataclasses, tuples, optionals) from its YAML form."""
    if value is None:
        return None
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        options = [option for option in typing.get_args(annotation) if option is not type(None)]
        return _from_plain(options[0], value)
    if dataclasses.is_dataclass(annotation):
        hints = typing.get_type_hints(annotation)
        return annotation(**{name: _from_plain(hints[name], item) for name, item in value.items()})
    if origin is tuple:
        arguments = typing.get_args(annotation)
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return tuple(_from_plain(arguments[0], item) for item in value)
        return tuple(_from_plain(argument, item) for argument, item in zip(arguments, value, strict=True))
    return value
