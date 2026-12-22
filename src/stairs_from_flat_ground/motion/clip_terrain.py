"""Terrain of a reference clip: the scene the clip was generated on (stairs, a block), as static boxes.

A clip ``<dir>/<clip>.csv`` is on terrain if ``<dir>/terrain/<clip>.json`` exists: ``{"ground_z": 0.0, "boxes":
[{"name", "center" (3), "half_size" (3), "quat_wxyz" (4, a rotation about z), "top"}, ...]}`` in the clip's frame (the
frame of its base positions; the ground is at z = 0).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TerrainBox:
    center: tuple[float, float, float]
    """Box center in the clip frame [m]."""
    half_size: tuple[float, float, float]
    """Half extents along the box's local axes [m]."""
    yaw: float
    """Rotation of the box about z [rad]."""

    @property
    def top(self) -> float:
        return self.center[2] + self.half_size[2]

    @property
    def quat_wxyz(self) -> tuple[float, float, float, float]:
        return (float(np.cos(self.yaw / 2)), 0.0, 0.0, float(np.sin(self.yaw / 2)))


def clip_terrain_path(clip_path: str) -> str:
    """Path of the terrain file of the clip file ``clip_path`` (it may not exist)."""
    directory, file = os.path.split(clip_path)
    return os.path.join(directory, "terrain", os.path.splitext(file)[0] + ".json")


def load_clip_terrain(clip_path: str) -> tuple[TerrainBox, ...] | None:
    """The boxes of the clip ``clip_path``, None if it is on flat ground (no terrain file)."""
    path = clip_terrain_path(clip_path)
    if not os.path.exists(path):
        return None
    with open(path) as file:
        scene = json.load(file)
    assert scene.get("ground_z", 0.0) == 0.0, f"{path}: the ground must be at z = 0"
    boxes = []
    for box in scene["boxes"]:
        w, x, y, z = box["quat_wxyz"]
        assert abs(x) < 1e-6 and abs(y) < 1e-6, f"{path}: only boxes rotated about z are supported"
        boxes.append(TerrainBox(tuple(box["center"]), tuple(box["half_size"]), float(2 * np.arctan2(z, w))))
    return tuple(boxes)


def terrain_height(boxes: tuple[TerrainBox, ...], xy: np.ndarray) -> np.ndarray:
    """(...) height of the clip's terrain at points ``xy`` (..., 2) of the clip frame: the highest box top over the
    point, 0 (the ground) outside every box."""
    height = np.zeros(xy.shape[:-1])
    for box in boxes:
        cos, sin = np.cos(box.yaw), np.sin(box.yaw)
        delta = xy - np.asarray(box.center[:2])
        local_x = cos * delta[..., 0] + sin * delta[..., 1]
        local_y = -sin * delta[..., 0] + cos * delta[..., 1]
        inside = (np.abs(local_x) <= box.half_size[0]) & (np.abs(local_y) <= box.half_size[1])
        height = np.where(inside, np.maximum(height, box.top), height)
    return height
