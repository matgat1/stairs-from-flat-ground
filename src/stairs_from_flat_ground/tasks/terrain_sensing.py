"""What the world-model training sees of the terrain (``--use-terrain``): exact height scans for the world model and the
critic, the base height above the terrain for the falls, and the noisy scan of the velocity encoder.

A state's base position is relative to its world's terrain origin (the spawn point of its sub-terrain, see
``Simulator.read_state``): the world position is base_pos + terrain_origin. Heights are lookups in the scene's height
map, which is piecewise constant: no gradient along x / y, but the gradient through the base height is kept (a scan
value is terrain height minus base height).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stairs_from_flat_ground.core.height_map import HeightMap
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.tasks.height_scan import HeightScan, HeightScanCfg, ScanNoiseCfg


@dataclass
class ScanErrors:
    """Errors of the deployed scan, drawn per episode (simulator) or per imagined rollout."""

    position: torch.Tensor
    """(num, 3) base position error [m]."""
    yaw: torch.Tensor
    """(num,) heading error [rad]."""

    @classmethod
    def draw(cls, noise: ScanNoiseCfg, num: int, device: str) -> ScanErrors:
        x, y, z = (torch.rand(num, 3, device=device) * 2 - 1).unbind(-1)
        half_x, half_y, half_z = noise.position  # floats, no device tensor: capturable in a CUDA graph
        return cls(
            position=torch.stack((x * half_x, y * half_y, z * half_z), -1),
            yaw=(torch.rand(num, device=device) * 2 - 1) * noise.yaw,
        )

    def replace(self, mask: torch.Tensor, errors: ScanErrors):
        """Take the rows of ``errors`` where ``mask`` (num,), in place."""
        self.position.copy_(torch.where(mask.unsqueeze(-1), errors.position, self.position))
        self.yaw.copy_(torch.where(mask, errors.yaw, self.yaw))


class TerrainSensing:
    def __init__(self, height_map: HeightMap, scan_cfg: HeightScanCfg, noise: ScanNoiseCfg, device: str):
        assert noise.max_delay_steps == 0, "scan delay: not implemented in the world-model training"
        assert scan_cfg.y_range[0] == -scan_cfg.y_range[1], "the mirror needs a scan symmetric in y"
        self.height_map = height_map
        self.height_scan = HeightScan(scan_cfg, device)
        self.noise = noise
        self.device = device
        self.dim = self.height_scan.dim
        num_x, num_y = scan_cfg.shape
        # Left-right mirror: point (i, j) of the mirrored scan is point (i, num_y - 1 - j) of the scan (x-major layout)
        i, j = torch.meshgrid(torch.arange(num_x), torch.arange(num_y), indexing="ij")
        self.mirror_index = (i * num_y + (num_y - 1 - j)).flatten().to(device)

    # ------------------------------------------------------------------ exact values
    def scan(self, state: State, terrain_origin: torch.Tensor) -> torch.Tensor:
        """(..., dim) exact scan of states (...) with their terrain origins (..., 3)."""
        return self.height_scan(self.height_map, state.base_pos + terrain_origin, state.base_rot)

    def base_height(self, state: State, terrain_origin: torch.Tensor) -> torch.Tensor:
        """(...) height of the base above the terrain right under it [m] (falls)."""
        base_pos_world = state.base_pos + terrain_origin
        return base_pos_world[..., 2] - self.height_map.height(base_pos_world[..., :2])

    def mirror(self, scan: torch.Tensor) -> torch.Tensor:
        """Scan of the left-right mirrored state (``algo.mirror``: reflection of the y axis)."""
        return scan[..., self.mirror_index]

    # ------------------------------------------------------------------ deployed scan (policy)
    def draw_errors(self, num: int) -> ScanErrors:
        return ScanErrors.draw(self.noise, num, self.device)

    def noisy_scan(self, state: State, terrain_origin: torch.Tensor, errors: ScanErrors) -> torch.Tensor:
        """(num, dim) the scan the robot would compute: pose errors of the episode, plus a uniform noise per cell."""
        scan = self.height_scan(
            self.height_map, state.base_pos + terrain_origin, state.base_rot, errors.position, errors.yaw
        )
        cell = self.noise.cell
        return scan + (torch.rand_like(scan) * 2 - 1) * cell
