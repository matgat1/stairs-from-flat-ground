"""Robot registry: ``--robot <name>`` -> the robot config class of that variant."""

from __future__ import annotations

from stairs_from_flat_ground.robots.base import RobotCfg
from stairs_from_flat_ground.robots.r1.r1_cfg import R1Cfg

ROBOTS: dict[str, type[RobotCfg]] = {"r1": R1Cfg}


def make_robot(name: str, **overrides) -> RobotCfg:
    """The robot config of the variant ``name`` with field ``overrides``."""
    if name not in ROBOTS:
        raise ValueError(f"unknown robot {name!r}, available: {sorted(ROBOTS)}")
    return ROBOTS[name](**overrides)
