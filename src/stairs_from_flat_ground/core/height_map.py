"""Height map: the terrain's height (top of its highest surface) on a regular grid of the world frame.

Made once (from a compiled MuJoCo model, or loaded from a file); every height query (policy height scan, rewards, fall
detection, resets) is then a lookup: a few device tensor operations, capturable in a CUDA graph. The same map, saved
with ``HeightMap.save``, is what the robot reads at deployment (built from the model of the real scene, queried with the
motion-capture pose).
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch


class HeightMap:
    """Terrain height on a regular grid of the world frame.

    ``heights[i, j]`` is the height of the cell whose x lies in [x0 + i r, x0 + (i + 1) r) and y in
    [y0 + j r, y0 + (j + 1) r) (r = resolution), sampled at the cell center. Outside the grid: ``void_height``.
    """

    def __init__(self, heights: torch.Tensor, origin: tuple[float, float], resolution: float, void_height: float,
                 tilted: torch.Tensor | None = None):  # fmt: skip
        self.heights = heights
        """(num_x, num_y) [m]."""
        self.origin = (float(origin[0]), float(origin[1]))
        """World (x, y) of the grid's lower corner [m]."""
        self.resolution = float(resolution)
        self.void_height = float(void_height)
        self.num_x, self.num_y = heights.shape
        self.tilted = tilted
        """(num_x, num_y) bool: the cell's surface is a slope; None without any slope. Not saved in the files."""

    def height(self, xy: torch.Tensor) -> torch.Tensor:
        """Terrain height (...) at world points ``xy`` (..., 2): the height of the cell holding the point."""
        i, j, inside = self._cell(xy)
        return torch.where(inside, self.heights[i, j], self.void_height)

    def on_slope(self, xy: torch.Tensor) -> torch.Tensor:
        """(...) bool: the terrain at world points ``xy`` (..., 2) is a slope (needs ``tilted``)."""
        i, j, inside = self._cell(xy)
        return inside & self.tilted[i, j]

    def _cell(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cell indices of world points, clamped to the grid, and whether the points are inside it."""
        i = torch.floor((xy[..., 0] - self.origin[0]) / self.resolution).long()
        j = torch.floor((xy[..., 1] - self.origin[1]) / self.resolution).long()
        inside = (i >= 0) & (i < self.num_x) & (j >= 0) & (j < self.num_y)
        return i.clamp(0, self.num_x - 1), j.clamp(0, self.num_y - 1), inside

    def to(self, device: str | torch.device) -> HeightMap:
        tilted = None if self.tilted is None else self.tilted.to(device)
        return HeightMap(self.heights.to(device), self.origin, self.resolution, self.void_height, tilted)

    # ------------------------------------------------------------------ files (deployment)
    def save(self, path: str):
        """npz: heights (num_x, num_y) float32, origin (2,), resolution, void_height."""
        np.savez_compressed(
            path,
            heights=self.heights.cpu().numpy().astype(np.float32),
            origin=np.array(self.origin),
            resolution=np.array(self.resolution),
            void_height=np.array(self.void_height),
        )

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cpu") -> HeightMap:
        data = np.load(path)
        return cls(
            torch.as_tensor(data["heights"], device=device),
            tuple(data["origin"]),
            float(data["resolution"]),
            float(data["void_height"]),
        )

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_model(
        cls, model: mujoco.MjModel, geoms: list[int] | np.ndarray, resolution: float, margin: float = 1.0
    ) -> HeightMap:
        """Rasterize the top surfaces of ``geoms`` (static boxes, horizontal planes) of ``model``. Each cell gets
        the highest top surface over its center (tilted boxes too: slopes). The grid covers the boxes plus ``margin``;
        outside any geom (and outside the grid) the height is the lowest box bottom minus 1 m (a void: a fall)."""
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        boxes, planes, tilted_boxes = [], [], []
        for geom in geoms:
            geom_type = model.geom_type[geom]
            rotation = data.geom_xmat[geom].reshape(3, 3)
            upright = rotation[2, 2] > 1 - 1e-9  # rotated about z only
            if geom_type == mujoco.mjtGeom.mjGEOM_PLANE:
                assert upright, f"geom {geom}: only horizontal planes are supported"
                planes.append(float(data.geom_xpos[geom, 2]))
            elif geom_type == mujoco.mjtGeom.mjGEOM_BOX and not upright:
                tilted_boxes.append((data.geom_xpos[geom].copy(), rotation.copy(), model.geom_size[geom].copy()))
            elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
                boxes.append((data.geom_xpos[geom].copy(), rotation[:2, :2].copy(), model.geom_size[geom].copy()))
            else:
                raise ValueError(f"geom {geom}: unsupported terrain geom type {geom_type}")
        assert boxes, "no box geom: a plane alone needs no height map"

        # Horizontal extent: corners of each box's rotated footprint
        corners = np.array(
            [
                center[:2] + rotation @ np.array((sx * half[0], sy * half[1]))
                for center, rotation, half in boxes
                for sx in (-1, 1)
                for sy in (-1, 1)
            ]
            + [
                center[:2] + sign * (np.abs(rotation) @ half)[:2]
                for center, rotation, half in tilted_boxes
                for sign in (-1, 1)
            ]
        )
        low = corners.min(0) - margin
        high = corners.max(0) + margin
        num_x, num_y = np.ceil((high - low) / resolution).astype(int)
        bottoms = [center[2] - half[2] for center, _, half in boxes]
        bottoms += [center[2] - np.abs(rotation[2]) @ half for center, rotation, half in tilted_boxes]
        void_height = min(bottoms) - 1.0
        heights = np.full((num_x, num_y), max(planes) if planes else void_height, dtype=np.float64)

        for center, rotation, half in boxes:
            top = center[2] + half[2]
            # Cells of the box's axis-aligned bounding rectangle, then the exact (rotated) footprint test
            extent = np.abs(rotation) @ half[:2]
            i0, j0 = np.floor((center[:2] - extent - low) / resolution).astype(int).clip(0)
            i1, j1 = np.ceil((center[:2] + extent - low) / resolution).astype(int)
            i1, j1 = min(i1, num_x), min(j1, num_y)
            if i1 <= i0 or j1 <= j0:
                continue
            x = low[0] + (np.arange(i0, i1) + 0.5) * resolution
            y = low[1] + (np.arange(j0, j1) + 0.5) * resolution
            offset = np.stack(np.meshgrid(x - center[0], y - center[1], indexing="ij"), -1)  # (nx, ny, 2) world
            local = offset @ rotation  # rotation^T offset: in the box frame
            inside = (np.abs(local[..., 0]) <= half[0]) & (np.abs(local[..., 1]) <= half[1])
            block = heights[i0:i1, j0:j1]
            heights[i0:i1, j0:j1] = np.where(inside, np.maximum(block, top), block)

        tilted = np.zeros((num_x, num_y), dtype=bool) if tilted_boxes else None
        for center, rotation, half in tilted_boxes:
            extent = (np.abs(rotation) @ half)[:2]
            i0, j0 = np.floor((center[:2] - extent - low) / resolution).astype(int).clip(0)
            i1, j1 = np.ceil((center[:2] + extent - low) / resolution).astype(int)
            x = low[0] + (np.arange(i0, min(i1, num_x)) + 0.5) * resolution
            y = low[1] + (np.arange(j0, min(j1, num_y)) + 0.5) * resolution
            # Vertical line through each cell center, in the box frame: offset + z * up. It is between the two faces of
            # axis k for z between (-half_k - offset_k) / up_k and (half_k - offset_k) / up_k; in the box: for all three
            offset = np.stack(np.meshgrid(x - center[0], y - center[1], indexing="ij"), -1) @ rotation[:2]
            up = np.where(np.abs(rotation[2]) < 1e-12, 1e-12, rotation[2])  # the world z axis in the box frame
            bounds = np.stack(((-half - offset) / up, (half - offset) / up))  # (2, nx, ny, 3)
            enter, leave = bounds.min(0).max(-1), bounds.max(0).min(-1)
            top = center[2] + leave
            block = heights[i0:i1, j0:j1]
            highest = (enter <= leave) & (top > block)
            tilted[i0:i1, j0:j1] |= highest
            heights[i0:i1, j0:j1] = np.where(highest, top, block)
        return cls(
            torch.as_tensor(heights, dtype=torch.float32), (low[0], low[1]), resolution, void_height,
            None if tilted is None else torch.as_tensor(tilted),
        )  # fmt: skip
