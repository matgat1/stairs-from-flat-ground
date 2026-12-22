"""Reference motion library: the clips of a directory, resampled to the control rate and concatenated.

Every per-frame tensor has the frames of all clips back to back on its first dimension (num_frames); a frame index
``frame`` addresses any clip. ``clip_start`` / ``clip_end`` give each clip's first and last frame.

The frames are also grouped in 1 s reset bins (``bin_*``): the reset curriculum samples where episodes start per bin.
"""

from __future__ import annotations

import glob
import os

import numpy as np
import torch

from stairs_from_flat_ground.core.kinematics import Kinematics
from stairs_from_flat_ground.core.rotations import matmul3, matvec3, quat_slerp, quat_to_mat, so3_log
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.motion.clip_terrain import TerrainBox, load_clip_terrain, terrain_height
from stairs_from_flat_ground.robots.base import MotionArrays, RobotCfg

CONTROL_DT = 0.02
"""Control period [s] (50 Hz): the clips are resampled to it."""
BIN_FRAMES = 50
"""Frames per reset bin (1 s)."""


class MotionLibrary:
    def __init__(
        self,
        robot: RobotCfg,
        kinematics: Kinematics,
        motion_dir: str | None = None,
        device: str = "cuda:0",
        files: list[str] | None = None,
        extra_motion_dirs: tuple[str, ...] = (),
    ):
        """Loads every ``*.csv`` of ``motion_dir`` (default: the robot's) and of ``extra_motion_dirs``, or the clip
        ``files`` if given, with ``robot.load_motion``, and resamples to CONTROL_DT.
        A clip with a terrain file (motion/clip_terrain.py) keeps its scene in ``clip_terrain``."""
        self.device = device
        motion_dir = motion_dir or robot.motion_dir
        if files is None:
            files = []
            for directory in (motion_dir, *extra_motion_dirs):
                found = sorted(glob.glob(os.path.join(directory, "*.csv")))
                assert found, f"no motion files *.csv in {directory}"
                files += found
        assert files, f"no motion files *.csv in {motion_dir}"
        self.motion_dir = motion_dir
        self.clip_names = [os.path.splitext(os.path.basename(path))[0] for path in files]
        assert len(set(self.clip_names)) == len(self.clip_names), "two clips have the same name"
        self.clip_terrain: list[tuple[TerrainBox, ...] | None] = [load_clip_terrain(path) for path in files]
        """Boxes of each clip's scene in the clip frame, None for a clip on flat ground."""

        clips = []
        for path, terrain in zip(files, self.clip_terrain, strict=True):
            clip = robot.load_motion(path, on_terrain=terrain is not None)
            clips.append(_resample(clip, CONTROL_DT))
        self._index_clips([len(base_pos) for base_pos, _, _ in clips])
        self.clip_on_terrain = torch.tensor([terrain is not None for terrain in self.clip_terrain], device=device)
        """(num_clips,) bool: the clip has a terrain (else flat ground)."""
        self.frame_on_terrain = self.clip_on_terrain[self.clip_of_frame]
        """(num_frames,) bool: the frame's clip has a terrain."""
        self._set_reference_states(clips, robot)
        self._set_body_states(kinematics)
        feet = [robot.tracked_bodies.index(foot) for foot in robot.feet]
        self._set_reference_foot_floor(feet)
        self._set_reference_foot_contact(feet)
        self._set_reset_bins()

    # ------------------------------------------------------------------ construction
    def _index_clips(self, clip_lengths: list[int]):
        self.clip_length = torch.tensor(clip_lengths, device=self.device)
        """(num_clips,) frames per clip."""
        lengths = torch.tensor(clip_lengths[:-1], dtype=torch.long)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), lengths)), 0).to(self.device)
        """(num_clips,) first frame of each clip."""
        self.clip_end = self.clip_start + self.clip_length - 1
        """(num_clips,) last frame of each clip (inclusive)."""
        self.num_frames = int(sum(clip_lengths))
        self.clip_of_frame = torch.cat(
            [torch.full((length,), clip, dtype=torch.long) for clip, length in enumerate(clip_lengths)]
        ).to(self.device)
        """(num_frames,) clip index of each frame."""

    def _set_reference_states(self, clips: list, robot: RobotCfg):
        base_pos, base_rot, base_lin_vel, base_ang_vel, joint_pos, joint_vel = [], [], [], [], [], []
        for clip_base_pos, clip_base_quat, clip_joint_pos in clips:
            rot = quat_to_mat(clip_base_quat)
            # Angular velocity (world frame) from central differences of the rotations
            ang_vel = torch.zeros_like(clip_base_pos)
            ang_vel[1:-1] = so3_log(matmul3(rot[2:], rot[:-2].transpose(-1, -2))) / (2 * CONTROL_DT)
            ang_vel[0] = so3_log(matmul3(rot[1], rot[0].T)) / CONTROL_DT
            ang_vel[-1] = so3_log(matmul3(rot[-1], rot[-2].T)) / CONTROL_DT
            base_pos.append(clip_base_pos)
            base_rot.append(rot)
            base_lin_vel.append(_finite_difference(clip_base_pos, CONTROL_DT))
            base_ang_vel.append(ang_vel)
            joint_pos.append(clip_joint_pos)
            joint_vel.append(_finite_difference(clip_joint_pos, CONTROL_DT))
        self.base_pos = torch.cat(base_pos).to(self.device)
        """(num_frames, 3) reference base position [m]."""
        self.base_rot = torch.cat(base_rot).to(self.device)
        """(num_frames, 3, 3) reference base orientation."""
        self.base_lin_vel = torch.cat(base_lin_vel).to(self.device)
        """(num_frames, 3) reference base linear velocity, world frame [m/s]."""
        self.base_ang_vel = torch.cat(base_ang_vel).to(self.device)
        """(num_frames, 3) reference base angular velocity, world frame [rad/s]."""
        self.joint_pos = torch.cat(joint_pos).to(self.device)
        """(num_frames, num_joints) reference joint positions [rad]."""
        self.joint_vel = torch.cat(joint_vel).to(self.device)
        """(num_frames, num_joints) reference joint velocities [rad/s], bounded by the robot's
        reference_joint_vel_limit (finite differences of retargeting glitches reach speeds no motor reaches: up to 69
        rad/s on the R1 crawls for a 20 rad/s limit). The positions are left untouched."""
        if robot.reference_joint_vel_limit_list is not None:
            limit = torch.tensor(robot.reference_joint_vel_limit_list, device=self.device)
            self.joint_vel = torch.maximum(torch.minimum(self.joint_vel, limit), -limit)
        base_rot_transposed = self.base_rot.transpose(-1, -2)
        self.base_lin_vel_local = matvec3(base_rot_transposed, self.base_lin_vel)
        """(num_frames, 3) reference base linear velocity in the base frame (goal features)."""
        self.base_ang_vel_local = matvec3(base_rot_transposed, self.base_ang_vel)
        """(num_frames, 3) reference base angular velocity in the base frame (goal features)."""

    def _set_body_states(self, kinematics: Kinematics):
        """Forward kinematics of the tracked bodies for every reference frame (in chunks, to bound the memory)."""
        chunks = []
        with torch.no_grad():
            for start in range(0, self.num_frames, 65536):
                frames = torch.arange(start, min(start + 65536, self.num_frames), device=self.device)
                chunks.append(kinematics.forward(self.reference_state(frames)))
        self.body_pos = torch.cat([chunk.pos for chunk in chunks])
        """(num_frames, num_tracked_bodies, 3) reference tracked-body positions [m]."""
        self.body_rot = torch.cat([chunk.rot for chunk in chunks])
        """(num_frames, num_tracked_bodies, 3, 3) reference tracked-body orientations."""
        self.body_lin_vel = torch.cat([chunk.lin_vel for chunk in chunks])
        """(num_frames, num_tracked_bodies, 3) reference tracked-body linear velocities [m/s]."""
        self.body_ang_vel = torch.cat([chunk.ang_vel for chunk in chunks])
        """(num_frames, num_tracked_bodies, 3) reference tracked-body angular velocities [rad/s]."""

    def _set_reference_foot_floor(self, feet: list[int]):
        floor = torch.zeros(self.num_frames, len(feet))
        foot_xy = self.body_pos[:, feet, :2].cpu().numpy()
        for clip, terrain in enumerate(self.clip_terrain):
            if terrain is not None:
                start, end = int(self.clip_start[clip]), int(self.clip_end[clip]) + 1
                floor[start:end] = torch.as_tensor(terrain_height(terrain, foot_xy[start:end]), dtype=torch.float32)
        self.reference_foot_floor = floor.to(self.device)
        """(num_frames, num_feet) height of the clip's terrain under each reference foot [m] (0 on flat ground)."""

    def _set_reference_foot_contact(self, feet: list[int], margin: float = 0.015, max_speed: float = 0.5):
        """Whether each reference foot touches the ground (``feet``: indices among the tracked bodies): below the
        clip's own floor + ``margin`` and slower than ``max_speed`` horizontally. The floor of a foot is the 5 %
        quantile of its height (above the terrain under it) in the clip: a fixed threshold misses the stance frames of
        clips whose retargeted feet sit ~1 cm higher."""
        height = self.body_pos[:, feet, 2] - self.reference_foot_floor
        horizontal_speed = self.body_lin_vel[:, feet, :2].norm(dim=-1)
        floor = torch.zeros_like(height)
        for clip in range(len(self.clip_names)):
            in_clip = self.clip_of_frame == clip
            floor[in_clip] = height[in_clip].quantile(0.05, dim=0)
        self.reference_foot_contact = ((height < floor + margin) & (horizontal_speed < max_speed)).float()
        """(num_frames, num_feet) 1 where the reference foot is in contact."""

    def _set_reset_bins(self):
        """1 s bins over the frames an episode can start from. A clip of length L gets ceil((L - 1) / 50) bins and
        its final frame belongs to its last bin (a bin holding only the final frame would start episodes at the clip
        end)."""
        bin_clip, bin_start = [], []
        for clip, length in enumerate(self.clip_length.tolist()):
            for bin_in_clip in range(max(1, int(np.ceil((length - 1) / BIN_FRAMES)))):
                bin_clip.append(clip)
                bin_start.append(int(self.clip_start[clip]) + bin_in_clip * BIN_FRAMES)
        self.num_bins = len(bin_start)
        self.bin_clip = torch.tensor(bin_clip, device=self.device)
        """(num_bins,) clip of each bin."""
        self.bin_start = torch.tensor(bin_start, device=self.device)
        """(num_bins,) first frame of each bin."""
        self.frame_bin = torch.zeros(self.num_frames, dtype=torch.long, device=self.device)
        """(num_frames,) bin of each frame."""
        for bin_index in range(self.num_bins):
            clip = bin_clip[bin_index]
            is_last_of_clip = bin_index + 1 == self.num_bins or bin_clip[bin_index + 1] != clip
            end = int(self.clip_end[clip]) + 1 if is_last_of_clip else bin_start[bin_index] + BIN_FRAMES
            self.frame_bin[bin_start[bin_index] : end] = bin_index

    # ------------------------------------------------------------------ queries
    @property
    def num_clips(self) -> int:
        return len(self.clip_names)

    def reference_state(self, frames: torch.Tensor) -> State:
        """Reference state of the frames (...)."""
        return State(
            base_pos=self.base_pos[frames],
            base_rot=self.base_rot[frames],
            base_lin_vel=self.base_lin_vel[frames],
            base_ang_vel=self.base_ang_vel[frames],
            joint_pos=self.joint_pos[frames],
            joint_vel=self.joint_vel[frames],
        )

    def clip_end_of(self, frames: torch.Tensor) -> torch.Tensor:
        """Last frame of the clip of each frame."""
        return self.clip_end[self.clip_of_frame[frames]]

    def future_frames(self, frames: torch.Tensor, num_future: int, stride: int = 1) -> torch.Tensor:
        """(batch, num_future) frames + 1, + 1 + stride, ..., + 1 + (num_future - 1) stride, held at the clip's last
        frame (the first one is always the next frame)."""
        future = frames.unsqueeze(-1) + 1 + stride * torch.arange(num_future, device=frames.device)
        return torch.minimum(future, self.clip_end_of(frames).unsqueeze(-1))


def _resample(clip: MotionArrays, dt: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(base_pos, base_quat, joint_pos) of the clip at period ``dt``: linear interpolation (slerp for rotations)."""
    base_pos, base_quat, joint_pos = (torch.tensor(x, dtype=torch.float32) for x in clip[:3])
    num_source_frames = base_pos.shape[0]
    num_frames = int(np.floor((num_source_frames - 1) / clip.fps / dt)) + 1
    # Position of each new frame on the source frame axis: previous source frame and fraction towards the next one
    source_time = torch.arange(num_frames, dtype=torch.float32) * dt * clip.fps
    previous = torch.clamp(source_time.floor().long(), max=num_source_frames - 2)
    fraction = (source_time - previous.float()).clamp(0, 1)
    base_pos = base_pos[previous] * (1 - fraction[:, None]) + base_pos[previous + 1] * fraction[:, None]
    joint_pos = joint_pos[previous] * (1 - fraction[:, None]) + joint_pos[previous + 1] * fraction[:, None]
    base_quat = quat_slerp(base_quat[previous], base_quat[previous + 1], fraction)
    return base_pos, base_quat, joint_pos


def _finite_difference(values: torch.Tensor, dt: float) -> torch.Tensor:
    """Time derivative along the first dimension: central differences, one-sided at both ends."""
    derivative = torch.zeros_like(values)
    derivative[1:-1] = (values[2:] - values[:-2]) / (2 * dt)
    derivative[0] = (values[1] - values[0]) / dt
    derivative[-1] = (values[-1] - values[-2]) / dt
    return derivative
