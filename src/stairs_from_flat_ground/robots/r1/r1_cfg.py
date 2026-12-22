"""Unitree R1, 22 DoF, from Unitree's public model (``assets/unitree_r1``, unitreerobotics/unitree_rl_mjlab).

* Model: ``r1_22dof.xml`` = Unitree's ``r1.xml`` with the two wrist_roll joints welded (the reference motions have no
  wrist joint): masses, inertias, joint ranges and collision geoms are Unitree's.
* Actuators: Unitree's position actuators of ``unitree_r1/r1_constants.py`` (kp, kd, effort limit, armature 0.01), no
  joint friction; action scale 0.25 effort limit / kp, as Unitree's ``R1_ACTION_SCALE``.
* Collisions: Unitree's ``*_collision`` geoms (sphere and box feet, a few meshes, torso box, hand capsules), set up as
  their ``FULL_COLLISION`` (feet: condim 3, priority 1; others: condim 1); self-collisions with ``self_collision``.
* Reference clips on flat ground are raised to the ground at load (their lowest point is not exactly at z = 0).
"""

from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass, field

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg

from stairs_from_flat_ground.core.sim_context import DomainRandomizationCfg, PushCfg
from stairs_from_flat_ground.paths import ASSETS_DIR, DATA_DIR
from stairs_from_flat_ground.robots.base import MotionArrays, RobotCfg, load_csv_xyzw, lowest_point_height

R1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
)  # fmt: skip
"""MJCF kinematic-tree order = motion CSV column order."""

R1_TRACKED_BODIES = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link",
)  # fmt: skip
"""BeyondMimic's 14 tracked bodies (base first)."""


@dataclass(frozen=True)
class ActuatorGroup:
    """One position-actuator group of Unitree's ``r1_constants.py``."""

    joint_pattern: str
    """Regex of the joint names of the group."""
    stiffness: float
    """kp [N m/rad]."""
    damping: float
    """kd [N m s/rad]."""
    effort_limit: float
    """[N m]."""
    armature: float = 0.01
    """[kg m^2]."""


UNITREE_ACTUATOR_GROUPS = (
    ActuatorGroup(r".*_(hip_pitch|hip_roll|hip_yaw|knee)_joint", stiffness=100.0, damping=2.0, effort_limit=60.0),
    ActuatorGroup(r".*_ankle_(pitch|roll)_joint", stiffness=40.0, damping=2.0, effort_limit=50.0),
    ActuatorGroup(r"waist_.*_joint", stiffness=100.0, damping=2.0, effort_limit=60.0),
    ActuatorGroup(r".*_shoulder_(pitch|roll)_joint", stiffness=40.0, damping=2.0, effort_limit=60.0),
    ActuatorGroup(r".*_(shoulder_yaw|elbow|wrist_roll)_joint", stiffness=20.0, damping=1.0, effort_limit=33.0),
)
"""Unitree's R1 actuators (unitree_rl_mjlab ``src/assets/robots/unitree_r1/r1_constants.py``)."""


def actuator_group(joint_name: str) -> ActuatorGroup:
    for group in UNITREE_ACTUATOR_GROUPS:
        if re.fullmatch(group.joint_pattern, joint_name):
            return group
    raise KeyError(joint_name)


REFERENCE_JOINT_VEL_LIMIT = 20.0
"""Bound on the reference joint velocities [rad/s] (retargeting glitches give finite-difference speeds no motor
reaches)."""

FOOT_GEOM_PATTERN = r"(left|right)_foot[1-5]_collision"
"""Unitree's foot colliders: four 1 cm spheres at the corners of the sole and a thin box under the foot."""

GROUND_QUANTILE = 0.05
"""Each clip on flat ground is raised so that this quantile of its per-frame lowest collider point is at z = 0."""


@dataclass(frozen=True, kw_only=True)
class R1Cfg(RobotCfg):
    name: str = "r1"
    mjcf_path: str = os.path.join(ASSETS_DIR, "unitree_r1", "r1_22dof.xml")
    joint_names: tuple[str, ...] = R1_JOINT_NAMES
    tracked_bodies: tuple[str, ...] = R1_TRACKED_BODIES
    feet: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")
    default_joint_pos: dict[str, float] = field(
        default_factory=lambda: {
            ".*_hip_pitch_joint": -0.222,
            ".*_knee_joint": 0.275,
            ".*_ankle_pitch_joint": -0.073,
            ".*_shoulder_pitch_joint": 0.372,
            ".*_elbow_joint": 0.874,
            "left_shoulder_roll_joint": 0.18,
            "right_shoulder_roll_joint": -0.18,
        }
    )
    init_height: float = 0.7384
    foot_flat_height: float = 0.055  # bottom of the foot spheres (Unitree's foot site) below the ankle_roll_link origin
    sole_extent: tuple[tuple[float, float], tuple[float, float]] | None = (
        (-0.05, 0.125),  # foot spheres at x -0.04 and 0.115, radius 0.01
        (-0.035, 0.035),  # at y +-0.025, radius 0.01
    )
    motion_dir: str = os.path.join(DATA_DIR, "r1_motions", "flat")
    motion_fps: float = 30.0
    domain_randomization: DomainRandomizationCfg = DomainRandomizationCfg(
        friction_range=(0.4, 1.25),
        # torso_link is 7.3 of 28.9 kg: +-16 cm in x moves the whole-body CoM by +-4 cm
        torso_com_range=((-0.16, 0.16), (-0.06, 0.06), (-0.03, 0.03)),
        joint_offset=0.01,
        torso_mass_add=(-1.0, 3.0),
        pd_gain_scale_range=(0.8, 1.2),
        joint_damping_add_range=(0.0, 0.5),
        action_delay_substeps=(0, 4),  # 0-20 ms
        push=PushCfg(interval_s=(5.0, 10.0), velocity=(0.3, 0.3, 0.0, 0.0, 0.0, 0.0)),
    )
    joint_vel_noise: float = 1.5
    self_collision: bool = True
    fall_height: float = 0.35  # pelvis standing at 0.74 m
    swing_clearance_height: float = 0.06
    deploy_fixed_joints: tuple[tuple[str, float, float, float], ...] = tuple(
        (f"{side}_wrist_roll_joint", 20.0, 1.0, 0.0) for side in ("left", "right")
    )

    @property
    def action_scale(self) -> dict[str, float]:
        """0.25 effort limit / kp (BeyondMimic, Unitree's ``R1_ACTION_SCALE``)."""
        return {
            name: 0.25 * actuator_group(name).effort_limit / actuator_group(name).stiffness for name in self.joint_names
        }

    @property
    def reference_joint_vel_limit(self) -> dict[str, float]:
        return {name: REFERENCE_JOINT_VEL_LIMIT for name in self.joint_names}

    def actuators(self) -> tuple[BuiltinPositionActuatorCfg, ...]:
        return tuple(
            BuiltinPositionActuatorCfg(
                target_names_expr=(name,),
                stiffness=actuator_group(name).stiffness,
                damping=actuator_group(name).damping,
                effort_limit=actuator_group(name).effort_limit,
                armature=actuator_group(name).armature,
            )
            for name in self.joint_names
        )

    def mujoco_spec(self) -> mujoco.MjSpec:
        """Unitree's collision geoms touch the ground, and each other with ``self_collision`` (MuJoCo excludes the
        parent-child pairs, the MJCF a few more). The visual meshes never collide."""
        spec = mujoco.MjSpec.from_file(self.mjcf_path)
        for actuator in list(spec.actuators):  # mjlab adds its own actuators
            spec.delete(actuator)
        for geom in spec.geoms:
            if not geom.name.endswith("_collision"):
                geom.contype, geom.conaffinity = 0, 0
                continue
            geom.contype, geom.conaffinity = (1 if self.self_collision else 0), 1
            if re.fullmatch(FOOT_GEOM_PATTERN, geom.name):
                geom.condim, geom.priority = 3, 1
                geom.friction = (0.6, geom.friction[1], geom.friction[2])
            else:
                geom.condim, geom.priority = 1, 0
        return spec

    def load_motion(self, path: str, on_terrain: bool = False) -> MotionArrays:
        clip = load_csv_xyzw(path, self.num_joints, self.motion_fps)
        if on_terrain:  # its retargeting put it on its scene (the ground quantile would sink a clip on the steps)
            return clip
        base_pos = clip.base_pos.copy()
        base_pos[:, 2] += self._ground_offset(base_pos, clip.base_quat, clip.joint_pos)
        return clip._replace(base_pos=base_pos)

    def _ground_offset(self, base_pos: np.ndarray, base_quat: np.ndarray, joint_pos: np.ndarray) -> float:
        """Vertical shift that puts the clip on the ground (GROUND_QUANTILE)."""
        model, geom_ids = _ground_colliders(self.mjcf_path)
        lowest = lowest_point_height(model, list(geom_ids), base_pos, base_quat, joint_pos, self.joint_names)
        return -float(np.quantile(lowest, GROUND_QUANTILE))


@functools.cache
def _ground_colliders(mjcf_path: str) -> tuple[mujoco.MjModel, tuple[int, ...]]:
    model = mujoco.MjModel.from_xml_path(mjcf_path)
    return model, tuple(g for g in range(model.ngeom) if model.geom(g).name.endswith("_collision"))
