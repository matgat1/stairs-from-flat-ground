"""Sim context xi: the domain-randomization parameters of each simulated world (SuperMimic paper §3.2, Table A.3).

The world model and the critic see xi (normalized), the policy does not. Part of xi is drawn once per world at startup
(ground friction, torso CoM offset and added mass), the rest at every episode (encoder offsets, PD gain scales, joint
friction and damping, command delay). Base velocity pushes are randomized too but are not part of xi: a pushed
transition is cut for the world model instead.

This module defines what is randomized and the layout of xi; drawing xi and writing it into the MuJoCo model is the
simulator's job (``stairs_from_flat_ground.sim.randomization``).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PushCfg:
    """Base velocity kicks at random intervals."""

    interval_s: tuple[float, float]
    """Time between two kicks [s], uniform."""
    velocity: tuple[float, float, float, float, float, float]
    """Half-ranges of the kick: world linear (x, y, z) [m/s] and angular (roll, pitch, yaw) [rad/s] velocity."""


@dataclass(frozen=True)
class DomainRandomizationCfg:
    """Randomized simulator parameters (uniform draws unless stated otherwise)."""

    friction_range: tuple[float, float]
    """Contact friction of the robot geoms, once per world. The ground has the bottom of the range: MuJoCo takes the
    largest friction of a contact pair, so the robot's value wins."""
    torso_com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    """CoM offset (x, y, z) [m] of the torso body, once per world."""
    joint_offset: float = 0.01
    """Half-range of the encoder offsets [rad], per joint and episode: the policy reads q + offset and the PD target
    moves by -offset, as on a robot whose encoder zero is off."""
    torso_mass_add: tuple[float, float] | None = None
    """Mass added to the torso body [kg], once per world; its inertia is scaled by the mass ratio."""
    pd_gain_scale_range: tuple[float, float] | None = None
    """Scale of kp and of kd (independent draws), per joint and episode, log-uniform."""
    joint_friction_scale_range: tuple[float, float] | None = None
    """Scale of each joint's dry friction (MuJoCo dof_frictionloss), per joint and episode."""
    joint_friction_add_range: tuple[float, float] | None = None
    """Dry friction added to each joint's frictionloss [N m], per joint and episode, result bounded at 0. Exclusive with
    joint_friction_scale_range."""
    joint_damping_add_range: tuple[float, float] | None = None
    """Viscous friction added to each joint's damping [N m s/rad], per joint and episode, result bounded at 0."""
    action_delay_substeps: tuple[int, int] | None = None
    """Command delay in physics substeps (5 ms), inclusive range, per episode: during the first ``delay`` substeps of a
    control step the actuators still track the previous target (at most 4 substeps = one control step)."""
    push: PushCfg | None = None
    """Base velocity kicks (not part of xi); None: no push."""
    randomize_ground_friction: bool = False
    """Give the bottom of ``friction_range`` to every geom that is not the robot's (ground, terrain boxes), so the
    robot's draw is the contact friction. False: only the geoms of body 0, which mjlab's ground is not in: the ground
    keeps friction 1 and the effective friction is max(1, robot friction) (the paper's setting)."""

    def __post_init__(self):
        assert self.joint_friction_scale_range is None or self.joint_friction_add_range is None, (
            "joint_friction_scale_range and joint_friction_add_range are exclusive"
        )

    @property
    def torso_com_scale(self) -> float:
        """Largest half-range of the torso CoM offset: the normalization scale of its three xi entries."""
        return max(max(abs(low), abs(high)) for low, high in self.torso_com_range)

    @property
    def has_action_delay(self) -> bool:
        """Whether s_{t+1} also depends on a_{t-1} (then an input of the world model)."""
        return self.action_delay_substeps is not None and self.action_delay_substeps[1] > 0

    def without_physics_randomization(self) -> DomainRandomizationCfg:
        """The same randomization without the physical-model terms: friction 1 (the evaluation value), no torso CoM /
        mass, PD gain or joint friction / damping randomization. Kept: encoder offsets, command delay and pushes. xi
        keeps the friction, joint offset and CoM entries (constant) and the delay."""
        return dataclasses.replace(
            self,
            friction_range=(1.0, 1.0),
            torso_com_range=((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
            torso_mass_add=None,
            pd_gain_scale_range=None,
            joint_friction_scale_range=None,
            joint_friction_add_range=None,
            joint_damping_add_range=None,
        )


def _center(value_range: tuple[float, float]) -> float:
    return (value_range[0] + value_range[1]) / 2


def _half_range(value_range: tuple[float, float]) -> float:
    """Normalization scale of a uniform draw; bounded below so a constant term (range of zero width) stays finite."""
    return max((value_range[1] - value_range[0]) / 2, 1e-6)


class SimContextLayout:
    """Slices of xi and its normalization (center, half-range of each draw) for the networks.

    Order of the terms (the world model and critic input order): friction (1),
    joint_offset (num_joints), com (3), then the optional terms that are on: com_mass_add (1), kp (num_joints),
    kd (num_joints), frictionloss or frictionloss_add (num_joints), damping_add (num_joints), delay (1).
    """

    def __init__(self, randomization: DomainRandomizationCfg, num_joints: int, device: str):
        self.slices: dict[str, slice] = {}
        centers: list[float] = []
        scales: list[float] = []

        def add(name: str, center: list[float], scale: list[float]):
            start = len(centers)
            self.slices[name] = slice(start, start + len(center))
            centers.extend(center)
            scales.extend(scale)

        cfg = randomization
        add("friction", [_center(cfg.friction_range)], [_half_range(cfg.friction_range)])
        add("joint_offset", [0.0] * num_joints, [max(cfg.joint_offset, 1e-6)] * num_joints)
        add("com", [0.0] * 3, [max(cfg.torso_com_scale, 1e-6)] * 3)
        if cfg.torso_mass_add is not None:
            add("com_mass_add", [_center(cfg.torso_mass_add)], [_half_range(cfg.torso_mass_add)])
        if cfg.pd_gain_scale_range is not None:
            gain_center, gain_scale = _center(cfg.pd_gain_scale_range), _half_range(cfg.pd_gain_scale_range)
            add("kp", [gain_center] * num_joints, [gain_scale] * num_joints)
            add("kd", [gain_center] * num_joints, [gain_scale] * num_joints)
        if cfg.joint_friction_scale_range is not None:
            add(
                "frictionloss",
                [_center(cfg.joint_friction_scale_range)] * num_joints,
                [_half_range(cfg.joint_friction_scale_range)] * num_joints,
            )
        if cfg.joint_friction_add_range is not None:
            add(
                "frictionloss_add",
                [_center(cfg.joint_friction_add_range)] * num_joints,
                [_half_range(cfg.joint_friction_add_range)] * num_joints,
            )
        if cfg.joint_damping_add_range is not None:
            add(
                "damping_add",
                [_center(cfg.joint_damping_add_range)] * num_joints,
                [_half_range(cfg.joint_damping_add_range)] * num_joints,
            )
        if cfg.action_delay_substeps is not None:
            add("delay", [_center(cfg.action_delay_substeps)], [_half_range(cfg.action_delay_substeps)])

        self.dim = len(centers)
        self.center = torch.tensor(centers, device=device)
        """(dim,) center of each entry's range."""
        self.scale = torch.tensor(scales, device=device)
        """(dim,) half-range of each entry's range."""

    def normalize(self, xi: torch.Tensor) -> torch.Tensor:
        """(..., dim) -> (..., dim) in [-1, 1] for uniform draws."""
        return (xi - self.center) / self.scale

    def get(self, xi: torch.Tensor, name: str) -> torch.Tensor:
        return xi[..., self.slices[name]]
