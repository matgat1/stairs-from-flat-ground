"""Robot description: what the simulator, the forward kinematics, the tasks and the exports need to know about a robot.

One class per robot (``robots/r1``), registered by name in ``stairs_from_flat_ground.robots``. A robot config is a
frozen dataclass: variants of a run (domain randomization, self-collision) are made with ``dataclasses.replace``.
"""

from __future__ import annotations

import functools
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from stairs_from_flat_ground.core.sim_context import DomainRandomizationCfg


def match_joint_values(patterns: dict[str, float], joint_names: tuple[str, ...], default: float) -> list[float]:
    """Value of each joint from a {regex: value} dict (the last matching pattern wins)."""
    values = []
    for name in joint_names:
        value = default
        for pattern, pattern_value in patterns.items():
            if re.fullmatch(pattern, name):
                value = pattern_value
        values.append(value)
    return values


class MotionArrays(NamedTuple):
    """One reference clip as loaded from disk, before resampling."""

    base_pos: np.ndarray
    """(num_frames, 3) base position [m]."""
    base_quat: np.ndarray
    """(num_frames, 4) base orientation, quaternion wxyz."""
    joint_pos: np.ndarray
    """(num_frames, num_joints) joint positions in the robot's joint order [rad]."""
    fps: float


def load_csv_xyzw(path: str, num_joints: int, fps: float) -> MotionArrays:
    """Clip CSV: one row per frame, base position (3), base quaternion xyzw (4), ``num_joints`` joint angles.
    An optional header line (column names) is skipped."""
    with open(path) as file:
        first_line = file.readline()
    has_header = any(character.isalpha() for character in first_line.replace("e", "").replace("E", ""))
    raw = np.loadtxt(path, delimiter=",", ndmin=2, skiprows=1 if has_header else 0)
    if raw.shape[1] != 7 + num_joints:
        raise ValueError(f"{path}: {raw.shape[1]} columns, expected 7 + {num_joints}")
    base_pos, quat_xyzw, joint_pos = raw[:, :3], raw[:, 3:7], raw[:, 7:]
    base_quat = np.concatenate((quat_xyzw[:, 3:4], quat_xyzw[:, :3]), -1)
    return MotionArrays(base_pos, base_quat, joint_pos, fps)


@dataclass(frozen=True, kw_only=True)
class RobotCfg(ABC):
    """A simulated robot. Subclasses give every field a default and implement the abstract methods."""

    name: str
    """Name of the variant in the registry (``--robot``)."""
    mjcf_path: str
    """Robot MJCF: the simulated entity and the torch forward kinematics are both built from it."""
    joint_names: tuple[str, ...]
    """Actuated joints in action / motion-file order (= the MJCF joint order)."""
    tracked_bodies: tuple[str, ...]
    """Bodies of the tracking reward; the first one is the base (anchor) body."""
    feet: tuple[str, ...]
    """Tracked bodies used as feet (contact reward, velocity-task foot terms, metrics)."""
    torso_body: str = "torso_link"
    """Body whose CoM and mass are randomized, and whose lean the velocity reward penalizes."""
    default_joint_pos: dict[str, float]
    """{joint regex: position [rad]} of the nominal pose; actions are offsets from it (other joints: 0)."""
    init_height: float
    """Base height of the nominal pose standing with flat feet [m]."""
    foot_flat_height: float
    """Height of the foot body origin above the ground when the foot stands flat [m]."""
    sole_extent: tuple[tuple[float, float], tuple[float, float]] | None = None
    """(x range, y range) of the sole in the foot body frame [m] (x forward); the sole is at z = -foot_flat_height.
    Stair rewards (foot clearance, foot over an edge); None: unknown."""
    motion_dir: str
    """Default directory of the reference clips (``*.csv``)."""
    motion_fps: float
    """Frame rate of the clip files."""
    domain_randomization: DomainRandomizationCfg
    joint_vel_noise: float = 0.5
    """Half-width of the uniform joint-velocity observation noise [rad/s] (paper Table A.1: 0.5)."""
    self_collision: bool = False
    """Whether the robot's self-collision geoms are simulated (otherwise its geoms only touch the ground)."""
    max_constraints: int = 500
    """MuJoCo-Warp constraint capacity per world (njmax)."""
    max_contacts: int = 128
    """MuJoCo-Warp contact capacity per world (nconmax)."""
    max_convex_contacts: int | None = None
    """MuJoCo-Warp convex-collision (CCD) contact capacity per world, pooled over the worlds (nccdmax); None:
    max_contacts."""
    velocity_command_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-1.0, 2.0),
        (-0.6, 0.6),
        (-1.5, 1.5),
    )
    """Velocity task: ranges of the random commands, vx and vy [m/s] in the heading frame, wz [rad/s]."""
    fall_height: float
    """Velocity task: base height below which the robot has fallen [m]."""
    swing_clearance_height: float = 0.08
    """Velocity task, swing-clearance penalty: target height of a moving foot above flat standing [m]."""
    mirror_flip_joints: tuple[str, ...] = ()
    """Joints whose sign the left-right mirror flips besides the ``*_roll_*`` / ``*_yaw_*`` ones."""
    mirror_pairs: tuple[tuple[str, str], ...] = (("left_", "right_"),)
    """(left, right) name parts the left-right mirror swaps to find the partner of a joint."""
    deploy_fixed_joints: tuple[tuple[str, float, float, float], ...] = ()
    """(name, kp, kd, position) of joints of the deployed robot that this model welds (written as uncontrolled joints
    by the deployment exports)."""

    # ------------------------------------------------------------------ per-joint values
    def mirror_partner(self, joint_name: str) -> str:
        """The joint of the other side (itself for a joint on the symmetry plane)."""
        for left, right in self.mirror_pairs:
            if left in joint_name:
                return joint_name.replace(left, right)
            if right in joint_name:
                return joint_name.replace(right, left)
        return joint_name

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def default_joint_pos_list(self) -> list[float]:
        return match_joint_values(self.default_joint_pos, self.joint_names, 0.0)

    @property
    @abstractmethod
    def action_scale(self) -> dict[str, float]:
        """{joint name: action scale [rad per unit action]}."""

    @property
    def action_scale_list(self) -> list[float]:
        return [self.action_scale[name] for name in self.joint_names]

    @property
    @abstractmethod
    def reference_joint_vel_limit(self) -> dict[str, float] | None:
        """{joint regex: bound on the reference joint velocities [rad/s]} (retargeting glitches give finite-difference
        speeds no motor reaches); None: unbounded."""

    @property
    def reference_joint_vel_limit_list(self) -> list[float] | None:
        if self.reference_joint_vel_limit is None:
            return None
        return match_joint_values(self.reference_joint_vel_limit, self.joint_names, float("inf"))

    # ------------------------------------------------------------------ feet and contacts
    @property
    def foot_contact_height(self) -> float:
        """Foot-body origin height below which a foot counts as in contact (flat foot + 1 cm)."""
        return self.foot_flat_height + 0.01

    @property
    def foot_penetration_height(self) -> float:
        """Foot-body origin height of a foot standing flat, minus 2 mm (penetration metric)."""
        return self.foot_flat_height - 0.002

    @property
    def has_action_delay(self) -> bool:
        """Whether s_{t+1} also depends on a_{t-1} (an input of the world model then)."""
        return self.domain_randomization.has_action_delay

    # ------------------------------------------------------------------ simulation
    @abstractmethod
    def mujoco_spec(self) -> mujoco.MjSpec:
        """The robot MJCF for mjlab, with the collision setup of ``self_collision``."""

    @abstractmethod
    def actuators(self) -> tuple[BuiltinPositionActuatorCfg, ...]:
        """MuJoCo position actuators of the joints (PD gains, effort limits, armature, joint friction)."""

    def entity_cfg(self) -> EntityCfg:
        """The mjlab entity of the robot."""
        return EntityCfg(
            init_state=EntityCfg.InitialStateCfg(
                pos=(0.0, 0.0, self.init_height), joint_pos=self.default_joint_pos, joint_vel={".*": 0.0}
            ),
            spec_fn=self.mujoco_spec,
            articulation=EntityArticulationInfoCfg(actuators=self.actuators(), soft_joint_pos_limit_factor=0.9),
        )

    @functools.cached_property
    def joint_limits(self) -> np.ndarray:
        """(num_joints, 2) MJCF joint ranges in joint order [rad]."""
        model = mujoco.MjModel.from_xml_path(self.mjcf_path)
        return np.array([model.jnt_range[model.joint(name).id] for name in self.joint_names])

    # ------------------------------------------------------------------ reference motions
    @abstractmethod
    def load_motion(self, path: str, on_terrain: bool = False) -> MotionArrays:
        """One clip file of ``motion_dir``, made consistent with the simulated robot (ground height, joint limits).
        ``on_terrain``: the clip has a terrain file (motion/clip_terrain.py) and is already placed on it (no ground
        height correction)."""


def lowest_point_height(
    model: mujoco.MjModel,
    geom_ids: list[int],
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    joint_pos: np.ndarray,
    joint_names: tuple[str, ...],
) -> np.ndarray:
    """(num_frames,) lowest world height of the geoms ``geom_ids`` (meshes: their vertices; spheres, capsules and boxes:
    exact) for the robot posed at base_pos (num_frames, 3), base_quat (num_frames, 4) wxyz, joint_pos (num_frames,
    num_joints)."""
    data = mujoco.MjData(model)
    joint_qpos_address = [model.jnt_qposadr[model.joint(name).id] for name in joint_names]
    num_frames = base_pos.shape[0]
    geom_center_height = np.zeros((num_frames, len(geom_ids)))
    geom_axes_height = np.zeros((num_frames, len(geom_ids), 3))  # third row of the geom rotation: z of its local axes
    for frame in range(num_frames):
        data.qpos[:3], data.qpos[3:7] = base_pos[frame], base_quat[frame]
        data.qpos[joint_qpos_address] = joint_pos[frame]
        mujoco.mj_kinematics(model, data)
        geom_center_height[frame] = data.geom_xpos[geom_ids, 2]
        geom_axes_height[frame] = data.geom_xmat[geom_ids].reshape(-1, 3, 3)[:, 2, :]
    lowest = np.full(num_frames, np.inf)
    for index, geom in enumerate(geom_ids):
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            vertex_height = geom_center_height[:, index : index + 1] + geom_axes_height[:, index] @ vertices.T
            lowest = np.minimum(lowest, vertex_height.min(-1))
        else:
            size, axes_height = model.geom_size[geom], np.abs(geom_axes_height[:, index])  # (3,), (num_frames, 3)
            geom_type = model.geom_type[geom]
            if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
                depth = axes_height @ size
            elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
                depth = size[0] + size[1] * axes_height[:, 2]
            else:  # sphere (other primitives: their first size)
                depth = np.full(num_frames, size[0])
            lowest = np.minimum(lowest, geom_center_height[:, index] - depth)
    return lowest
