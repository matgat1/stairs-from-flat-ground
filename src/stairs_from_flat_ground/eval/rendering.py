"""Offscreen rendering helpers: a scene with the simulated robot and its reference as a ghost, and the ffmpeg binary."""

from __future__ import annotations

import os
import re
import shutil

import mujoco
import numpy as np

from stairs_from_flat_ground.robots.base import RobotCfg


def ffmpeg_executable() -> str:
    """System ffmpeg if installed, else the binary bundled with the imageio-ffmpeg dependency."""
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def rotation_matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    """(3, 3) rotation matrix -> quaternion (4,) wxyz."""
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rotation.reshape(-1).astype(np.float64))
    return quat


def robot_and_ghost_xml(robot: RobotCfg, ghost_alpha: float = 0.25) -> str:
    """MJCF of the robot (opaque) and a copy of it (bodies prefixed ``ref_``, visual only, translucent blue) for the
    reference, on a checker floor. qpos layout: robot (7 + num_joints), then ghost (7 + num_joints)."""
    xml = open(robot.mjcf_path).read()
    mjcf_dir = os.path.dirname(os.path.abspath(robot.mjcf_path))
    xml = re.sub(r'meshdir="([^"]*)"', lambda m: 'meshdir="' + os.path.join(mjcf_dir, m.group(1)) + '/"', xml)
    body = xml[xml.index(f'<body name="{robot.tracked_bodies[0]}"') : xml.index("</worldbody>")]
    # the simulated robot is drawn opaque (the R1 MJCF's visuals are translucent)
    xml = xml.replace(body, re.sub(r'rgba="([^" ]+ [^" ]+ [^" ]+) [^" ]+"', r'rgba="\1 1"', body))
    ghost = re.sub(r' name="([^"]+)"', r' name="ref_\1"', body)
    # MJCFs with separate collision geometry: the ghost keeps only the visuals; colors given by a
    # material (no rgba) get an rgba so the ghost color below applies to them too
    ghost = re.sub(r'<geom\b[^>]*class="collision"[^>]*/>', "", ghost)
    ghost = re.sub(r'<geom\b[^>]*class="foot"[^>]*/>', "", ghost)
    ghost = re.sub(
        r"<geom\b[^>]*/>",
        lambda m: re.sub(r' material="[^"]*"', "" if "rgba=" in m.group(0) else ' rgba="0 0 0 1"', m.group(0)),
        ghost,
    )
    ghost = re.sub(r'rgba="[^"]*"', f'rgba="0.35 0.65 1.0 {ghost_alpha}"', ghost)
    ghost = re.sub(r' (contype|conaffinity|group)="[^"]*"', "", ghost)
    ghost = ghost.replace("<geom ", '<geom contype="0" conaffinity="0" group="1" ')
    scene = """
    <light pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="0" conaffinity="0"/>
    """
    xml = xml.replace("</worldbody>", ghost + scene + "</worldbody>")
    assets = """
    <texture name="grid" type="2d" builtin="checker" rgb1="0.92 0.93 0.94" rgb2="0.80 0.82 0.85" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" rgb2="0.75 0.8 0.88" width="256" height="256"/>
    """  # noqa: E501
    xml = xml.replace("<asset>", "<asset>" + assets, 1)
    if "<visual>" not in xml:
        visual = '<visual><global offwidth="1920" offheight="1080"/><quality shadowsize="4096"/></visual>\n  <asset>'
        xml = xml.replace("<asset>", visual, 1)
    return xml
