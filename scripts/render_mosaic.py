"""Mosaic video of a recording (``scripts/evaluate.py --checkpoint <ckpt> --record <npz>``): a grid of tiles, each
playing a queue of clips.

Every tile plays its clips one after the other, each for its own length (a clip whose rollout terminated early stays
frozen with a "terminated" badge until its length is over), then moves to the next clip. The clips are dealt to the
tiles so the queues end at about the same time (longest clip first to the shortest queue), then each queue is played
in name order; a tile whose queue is over shows its last frame until the video ends. Robot solid, reference as a ghost
anchored to the robot's xy.

Usage:
  uv run python scripts/render_mosaic.py traj.npz out.mp4                      # every clip, 3 x 3 grid
  uv run python scripts/render_mosaic.py traj.npz out.mp4 --clips A B C D      # these clips, 2 x 2 grid
  ... --cols 4 --rows 3 --width 480 --height 270 --max-seconds 60
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from stairs_from_flat_ground.config import RobotName  # noqa: E402
from stairs_from_flat_ground.eval.rendering import (  # noqa: E402
    ffmpeg_executable,
    robot_and_ghost_xml,
    rotation_matrix_to_quat,
)
from stairs_from_flat_ground.robots import make_robot  # noqa: E402

STEP_DT = 0.02  # recording step (50 Hz control)


@dataclass
class RenderMosaicArgs:
    recording: tyro.conf.Positional[str]
    """npz written by scripts/evaluate.py --record."""
    out: tyro.conf.Positional[str]
    """Output mp4."""
    clips: list[str] | None = None
    """Clip names to show; None: every clip of the recording."""
    cols: int | None = None
    """Tiles per row; None: 3 (or fewer when fewer clips)."""
    rows: int | None = None
    """Tile rows; None: cols, or fewer when the clips fill fewer rows."""
    width: int = 640
    """Tile width [px]."""
    height: int = 360
    """Tile height [px]."""
    fps: int = 25
    in_order: bool = False
    """One clip per tile in the --clips order (row by row), instead of the longest-first dealing."""
    max_seconds: float | None = None
    """Cut the video after this many seconds."""
    robot: RobotName | None = None
    """Robot model to draw; None: the recording's."""
    ghost_alpha: float = 0.25
    """Opacity of the reference ghost (0 hides it)."""
    distance: float = 3.6
    azimuth: float = 135.0
    elevation: float = -12.0


def short_name(clip: str) -> str:
    """ACCAD-Male2Walking_c3d-B22_-__side_step_left_poses -> 'B22 - side step left' (other datasets: unchanged)."""
    name = clip.removesuffix("_poses")
    if name.startswith("ACCAD-") and name.count("-") >= 2:
        name = name.split("-", 2)[2]
    return " ".join(name.replace("_", " ").split())


def deal(clips: list[int], lengths: np.ndarray, num_tiles: int) -> list[list[int]]:
    """Longest-first assignment to the tile with the shortest queue, so all tiles end at about the same time."""
    queues, total = [[] for _ in range(num_tiles)], np.zeros(num_tiles)
    for clip in sorted(clips, key=lambda c: -lengths[c]):
        tile = int(np.argmin(total))
        queues[tile].append(clip)
        total[tile] += lengths[clip]
    return queues


def draw_label(draw: ImageDraw.ImageDraw, xy, text: str, font, fill, text_color, rounded: bool = False):
    """Text on a filled box."""
    box = draw.textbbox(xy, text, font=font)
    if rounded:
        draw.rounded_rectangle((box[0] - 8, box[1] - 4, box[2] + 8, box[3] + 4), radius=8, fill=fill)
    else:
        draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=fill)
    draw.text(xy, text, fill=text_color, font=font)


def main(args: RenderMosaicArgs):
    # recording layout: base_pos (steps, rollouts, 3), base_quat (steps, rollouts, 4) wxyz, joint_pos (steps,
    # rollouts, num_joints), frame (steps, rollouts) index into the reference arrays, alive (steps, rollouts);
    # reference_* (total frames, ...) all clips concatenated, clip_length (clips,). One rollout per clip.
    recording = dict(np.load(args.recording))
    names = [str(name) for name in recording["clip_names"]]
    clips = [names.index(name) for name in args.clips] if args.clips else list(range(len(names)))
    cols = args.cols or min(3, len(clips))
    rows = args.rows or min(cols, -(-len(clips) // cols))
    num_tiles = min(cols * rows, len(clips))
    # steps of each clip's rollout: clip_length reference frames -> clip_length - 1 transitions, + the start state
    lengths = recording["clip_length"].astype(int)
    if args.in_order:
        assert len(clips) <= cols * rows, "--in-order: one clip per tile, give at most cols x rows clips"
        queues = [[clip] for clip in clips]
    else:
        queues = deal(clips, lengths, num_tiles)
    # per tile: list of (clip, first video step, step count)
    schedule = []
    for queue in queues:
        start, items = 0, []
        for clip in sorted(queue, key=lambda c: names[c]):
            items.append((clip, start, int(lengths[clip])))
            start += int(lengths[clip])
        schedule.append(items)
    total_steps = max(items[-1][1] + items[-1][2] for items in schedule)
    if args.max_seconds:
        total_steps = min(total_steps, int(args.max_seconds / STEP_DT))
    stride = int(round(1 / (STEP_DT * args.fps)))
    print(
        f"{len(clips)} clips on {num_tiles} tiles ({cols} x {rows}), {total_steps * STEP_DT / 60:.1f} min of video, "
        f"{len(range(0, total_steps, stride))} frames",
        flush=True,
    )

    robot = make_robot(args.robot or str(recording["robot"]))
    nq = 7 + robot.num_joints
    lookat_z = float(np.median(recording["reference_base_pos"][:, 2]))
    model = mujoco.MjModel.from_xml_string(robot_and_ghost_xml(robot, args.ghost_alpha))
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.55
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, args.height, args.width)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = args.distance, args.azimuth, args.elevation
    scale = max(1.0, args.height / 360)
    font = ImageFont.load_default(size=int(15 * scale))
    recorded_steps = recording["base_pos"].shape[0]
    # first recorded step at which each clip's rollout is no longer alive (terminated or clip end); None: always alive
    alive = recording["alive"]
    first_dead = [int(np.argmin(alive[:, c])) if not alive[:, c].all() else None for c in range(len(names))]

    video_width, video_height = cols * args.width, rows * args.height
    ffmpeg = subprocess.Popen(
        [ffmpeg_executable(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{video_width}x{video_height}", "-r", str(args.fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    cursor = [0] * num_tiles  # index of the current clip of each tile
    for video_frame, step in enumerate(range(0, total_steps, stride)):
        canvas = Image.new("RGB", (video_width, video_height))
        for tile in range(num_tiles):
            items = schedule[tile]
            while cursor[tile] + 1 < len(items) and step >= items[cursor[tile] + 1][1]:
                cursor[tile] += 1
            clip, clip_start, clip_steps = items[cursor[tile]]
            clip_step = min(step - clip_start, clip_steps - 1)  # held at its last step once the queue is over
            dead = first_dead[clip]
            # a rollout ends at the clip end (dead = clip_steps - 1) or earlier by a termination; it shows its last
            # state after
            terminated = dead is not None and dead < clip_steps - 1 and clip_step >= dead
            shown = min(clip_step, dead) if dead is not None else clip_step
            shown = min(shown, recorded_steps - 1)
            frame = int(recording["frame"][shown, clip])
            data.qpos[0:3] = recording["base_pos"][shown, clip]
            data.qpos[3:7] = recording["base_quat"][shown, clip]
            data.qpos[7:nq] = recording["joint_pos"][shown, clip]
            # ghost: reference pose with its base moved to the robot's xy
            data.qpos[nq : nq + 2] = recording["base_pos"][shown, clip][:2]
            data.qpos[nq + 2] = recording["reference_base_pos"][frame][2]
            data.qpos[nq + 3 : nq + 7] = rotation_matrix_to_quat(recording["reference_base_rot"][frame])
            data.qpos[nq + 7 : 2 * nq] = recording["reference_joint_pos"][frame]
            mujoco.mj_kinematics(model, data)
            camera.lookat[:] = [data.qpos[0], data.qpos[1], lookat_z]
            renderer.update_scene(data, camera=camera)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            label = f"{short_name(names[clip])}   {clip_step * STEP_DT:4.1f}/{(clip_steps - 1) * STEP_DT:.1f}s"
            draw_label(draw, (int(8 * scale), int(6 * scale)), label, font, (255, 255, 255), (20, 20, 20))
            if terminated:
                xy = (int(8 * scale), int(args.height - 30 * scale))
                draw_label(draw, xy, "terminated", font, (235, 104, 52), (255, 255, 255), rounded=True)
            canvas.paste(image, ((tile % cols) * args.width, (tile // cols) * args.height))
        ffmpeg.stdin.write(np.asarray(canvas).tobytes())
        if video_frame % 500 == 0:
            print(f"  {step * STEP_DT / 60:.1f} / {total_steps * STEP_DT / 60:.1f} min", flush=True)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()  # free the EGL context now (at interpreter exit it raises a harmless EGLError)
    print("wrote", args.out)


if __name__ == "__main__":
    main(tyro.cli(RenderMosaicArgs))
