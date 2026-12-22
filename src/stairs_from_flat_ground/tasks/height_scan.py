"""Height scan: the terrain around the robot as the policy sees it.

A grid of points fixed in the heading frame of the base (x forward, y left, z up; centered on the base, yaw only), and
at each point the terrain height relative to the base height, clipped to [-clip, clip]:
    scan[k] = clip(h(base_xy + R_yaw p_k) - base_z)
Point order: x-major (p_k = (x_i, y_j), k = i num_y + j), x from x_range[0], y from y_range[0]. In simulation h is the
terrain's height map and the base pose the simulator's; on the robot, the map of the real scene and the motion-capture
pose (same computation).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stairs_from_flat_ground.core.height_map import HeightMap
from stairs_from_flat_ground.core.rotations import yaw_mat


@dataclass(frozen=True)
class HeightScanCfg:
    x_range: tuple[float, float] = (-0.4, 0.8)
    """Forward extent of the scan [m] (both ends included)."""
    y_range: tuple[float, float] = (-0.4, 0.4)
    """Lateral extent [m] (both ends included)."""
    spacing: float = 0.05
    """Distance between neighbouring points [m]."""
    clip: float = 1.0
    """Relative heights are clipped to [-clip, clip] [m]."""

    def axis(self, extent: tuple[float, float]) -> list[float]:
        count = round((extent[1] - extent[0]) / self.spacing) + 1
        return [extent[0] + k * self.spacing for k in range(count)]

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.axis(self.x_range)), len(self.axis(self.y_range))

    @property
    def dim(self) -> int:
        num_x, num_y = self.shape
        return num_x * num_y


@dataclass(frozen=True)
class ScanNoiseCfg:
    """Errors of the deployed scan (motion-capture pose, scene model), drawn per episode except the cell noise."""

    position: tuple[float, float, float] = (0.02, 0.02, 0.02)
    """Half-ranges of the base position error (x, y, z) [m] (mocap marker frame / scene model alignment)."""
    yaw: float = 0.05
    """Half-range of the heading error [rad] (~3 deg)."""
    cell: float = 0.01
    """Half-range of the uniform noise of each scan value, every step [m]."""
    max_delay_steps: int = 2
    """The scan is 0 to this many control steps old (mocap latency)."""


class HeightScan:
    def __init__(self, cfg: HeightScanCfg, device: str):
        self.cfg = cfg
        x = torch.tensor(cfg.axis(cfg.x_range), device=device)
        y = torch.tensor(cfg.axis(cfg.y_range), device=device)
        self.points = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
        """(dim, 2) scan points in the heading frame, x-major."""
        self.dim = self.points.shape[0]

    def world_points(
        self, base_pos: torch.Tensor, base_rot: torch.Tensor, yaw_error: torch.Tensor | None = None
    ) -> torch.Tensor:
        """(..., dim, 2) world (x, y) of the scan points for world-frame base positions (..., 3) and rotations
        (..., 3, 3); ``yaw_error`` (...): the heading is believed off by this angle [rad]."""
        heading = yaw_mat(base_rot)[..., :2, :2]  # (..., 2, 2)
        if yaw_error is not None:
            cos, sin = torch.cos(yaw_error), torch.sin(yaw_error)
            error = torch.stack((torch.stack((cos, -sin), -1), torch.stack((sin, cos), -1)), -2)
            heading = heading @ error
        return base_pos[..., None, :2] + torch.einsum("...ij,kj->...ki", heading, self.points)

    def __call__(
        self,
        height_map: HeightMap,
        base_pos: torch.Tensor,
        base_rot: torch.Tensor,
        position_error: torch.Tensor | None = None,
        yaw_error: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """(..., dim) terrain height minus base height at the scan points, clipped. ``position_error`` (..., 3),
        ``yaw_error`` (...): the scan of a base believed at base_pos + position_error, heading + yaw_error."""
        return self.scan(height_map, base_pos, base_rot, position_error, yaw_error)

    def compile(self):
        """Replace ``scan`` by its torch.compile'd version (fused kernels: training on many worlds)."""
        self.scan = torch.compile(self.scan)

    def scan(
        self,
        height_map: HeightMap,
        base_pos: torch.Tensor,
        base_rot: torch.Tensor,
        position_error: torch.Tensor | None,
        yaw_error: torch.Tensor | None,
    ) -> torch.Tensor:
        """``__call__`` (the method torch.compile replaces)."""
        if position_error is not None:
            base_pos = base_pos + position_error
        heights = height_map.height(self.world_points(base_pos, base_rot, yaw_error))
        return torch.clamp(heights - base_pos[..., None, 2], -self.cfg.clip, self.cfg.clip)
