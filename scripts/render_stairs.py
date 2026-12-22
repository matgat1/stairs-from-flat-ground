"""Mosaic video of a velocity policy on stairs: one tile per (direction, step height), side camera following the robot.

    uv run python scripts/render_stairs.py --run-dir <run> --out stairs.mp4                 # or stairs.gif
    uv run python scripts/render_stairs.py --run-dir <run> --out stairs.gif --heights 0.10 0.16 --directions up

The policy walks with a fixed command from the spawn platform of closed staircases (nominal model, exact height scan,
as ``scripts/evaluate_stairs.py``). Tiles: row-major over ``directions`` x ``heights``. A ``.gif`` output is made with
a two-pass ffmpeg palette (smaller tiles and frame rate are advisable).
"""

from __future__ import annotations

import dataclasses
import glob
import os
import subprocess
import tempfile
from dataclasses import dataclass

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402
from PIL import Image  # noqa: E402

from stairs_from_flat_ground.config import load_config  # noqa: E402
from stairs_from_flat_ground.eval.rendering import ffmpeg_executable  # noqa: E402
from stairs_from_flat_ground.sim.terrain import TERRAIN_TYPES, StairsTerrainCfg  # noqa: E402


@dataclass
class RenderStairsArgs:
    run_dir: str
    out: str
    """Output .mp4 or .gif."""
    checkpoint: str | None = None
    """Default: the run's last ckpt_*.pt."""
    heights: tuple[float, ...] = (0.10, 0.14, 0.18)
    """Step heights [m], one tile column each."""
    directions: tuple[str, ...] = ("up", "down")
    """Tile rows: "up" and / or "down"."""
    command: tuple[float, float, float] = (0.5, 0.0, 0.0)
    """(vx, vy, wz) held for the whole rollout."""
    seconds: float = 8.0
    """Length of the rollout [s]."""
    start: tuple[float, ...] = (0.0,)
    """Start of each tile's video [s] (cuts the walk on the spawn platform): one value, or one per tile."""
    stop: tuple[float, ...] = ()
    """End of each tile's video [s]: one value, or one per tile; default: the end of the rollout."""
    tile_width: int = 480
    tile_height: int = 360
    fps: int = 25
    """Frame rate of the video (the control rate is 50 Hz: every 2nd step at 25)."""
    camera_distance: float = 2.6
    num_steps: int | None = None
    """Risers of each staircase (wider spawn platform); default: the training terrain's (5 treads + the platform)."""
    sequential: bool = False
    """Play the tiles one after the other in a single view (e.g. up then down) instead of a mosaic."""
    seed: int = 0


def record(args: RenderStairsArgs) -> tuple[np.ndarray, mujoco.MjModel]:
    """(num_tiles, num_steps, qpos size) robot qpos in the world frame of each tile's rollout, and the scene model."""
    from stairs_from_flat_ground.components import build_components
    from stairs_from_flat_ground.core.rotations import mat_to_quat
    from stairs_from_flat_ground.eval.stairs_evaluator import PolicyController, StairsEvaluator

    cfg = load_config(os.path.join(args.run_dir, "config.yaml"))
    assert cfg.use_terrain, "a run trained on terrains (--use-terrain) is expected"
    checkpoint = args.checkpoint or sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))[-1]
    components = build_components(cfg)
    components.policy.load_state_dict(torch.load(checkpoint, map_location=cfg.device, weights_only=False)["policy"])
    components.policy.eval()
    # One level per requested height (a range of one height when a single one is given)
    heights = sorted(args.heights)
    terrain = StairsTerrainCfg(
        stair_styles=("closed",),
        step_height_range=(heights[0], heights[-1]),
        num_levels=len(heights),
    )
    if args.num_steps is not None:
        # mjlab's staircase has int(span / (2 step_width)) treads + the riser of the platform, with span = sub-terrain
        # size - 2 borders - platform width: a wider platform leaves fewer steps
        assert args.num_steps >= 1, "--num-steps: at least 1"
        span = (2 * args.num_steps - 1) * terrain.step_width  # middle of the span range giving num_steps - 1 treads
        platform_width = terrain.sub_terrain_size[0] - 2 * terrain.sub_terrain_border - span
        terrain = dataclasses.replace(terrain, platform_width=platform_width)
    steps = int(args.seconds * 50)
    evaluator = StairsEvaluator(
        components, terrain, 1, args.command, steps, height_scan=cfg.terrain.height_scan, strike_force=1e9
    )
    environment = evaluator.environment
    level_of = {
        height: min(range(terrain.num_levels), key=lambda i: abs(terrain.step_height(i) - height)) for height in heights
    }
    type_of = {"up": TERRAIN_TYPES.index("stairs_up"), "down": TERRAIN_TYPES.index("stairs_down")}
    # World index of a (type, level) cell with one repeat: type x num_levels + level
    worlds = [
        type_of[direction] * terrain.num_levels + level_of[height]
        for direction in args.directions
        for height in args.heights
    ]

    environment.place(evaluator.level, evaluator.terrain_type)
    environment.command.copy_(evaluator.command.expand_as(environment.command))
    environment.command_timer.fill_(10**9)
    controller = PolicyController(components)
    controller.reset(environment)
    qpos = []
    with torch.no_grad():
        for _ in range(steps):
            state = environment.simulator.read_state()
            base_pos = environment.base_pos_world(state)
            qpos.append(torch.cat((base_pos, mat_to_quat(state.base_rot), state.joint_pos), -1)[worlds].cpu())
            environment.step(controller.act(environment))
    return torch.stack(qpos, 1).numpy(), environment.simulator.sim.mj_model


def render(args: RenderStairsArgs, qpos: np.ndarray, model: mujoco.MjModel):
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, args.tile_height, args.tile_width)
    terrain = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    # Robot: opaque visual meshes; collision geoms (group 3) hidden
    robot_visual = (model.geom_group == 2) & (model.geom_bodyid != terrain) & (model.geom_bodyid != 0)
    model.geom_rgba[robot_visual, 3] = 1.0
    # Terrain: two neutral stone tones instead of the per-terrain-type colors, alternating with the height of the
    # box tops (1 cm bins) so that consecutive steps contrast, also when seen from above (stairs down)
    terrain_geoms = np.flatnonzero(model.geom_bodyid == terrain)
    tops = np.round((model.geom_pos[terrain_geoms, 2] + model.geom_size[terrain_geoms, 2]) * 100.0)
    tone = np.searchsorted(np.unique(tops), tops) % 2
    model.geom_rgba[terrain_geoms] = np.where(tone[:, None] == 0, (0.78, 0.76, 0.72, 1.0), (0.58, 0.56, 0.53, 1.0))
    model.geom_matid[terrain_geoms] = -1
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    num_tiles, num_steps, _ = qpos.shape
    columns = len(args.heights)

    # Video window of each tile, in control steps (50 Hz)
    def per_tile(values: tuple[float, ...], default: float) -> list[int]:
        values = values or (default,)
        assert len(values) in (1, num_tiles), "--start / --stop: one value, or one per tile"
        return [min(round(value * 50), num_steps) for value in (values * num_tiles if len(values) == 1 else values)]

    first_step, end_step = per_tile(args.start, 0.0), per_tile(args.stop, num_steps / 50)
    cameras, lookat = [], []
    for tile in range(num_tiles):
        # Side view of the walking direction (start to end of the rollout)
        direction = qpos[tile, -1, :2] - qpos[tile, 0, :2]
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance, camera.elevation = args.camera_distance, -12.0
        camera.azimuth = np.degrees(np.arctan2(direction[1], direction[0])) + 90.0
        cameras.append(camera)
        lookat.append(qpos[tile, first_step[tile], :3].copy())
    stride = max(1, round(50 / args.fps))
    # Sky: a vertical gradient on the background pixels (no geometry in the segmentation render) instead of black
    sky_rows = np.linspace(0.0, 1.0, args.tile_height)[:, None, None]
    sky = ((1 - sky_rows) * np.array((120, 170, 225)) + sky_rows * np.array((215, 230, 245))).astype(np.uint8)
    sky = np.broadcast_to(sky, (args.tile_height, args.tile_width, 3))
    with tempfile.TemporaryDirectory() as frames_dir:

        def tile_image(tile: int, step: int) -> np.ndarray:
            data.qpos[: qpos.shape[-1]] = qpos[tile, step]
            mujoco.mj_forward(model, data)
            lookat[tile] = 0.85 * lookat[tile] + 0.15 * data.qpos[:3]  # smoothed tracking
            cameras[tile].lookat[:] = lookat[tile]
            renderer.update_scene(data, cameras[tile], options)
            image = renderer.render()
            renderer.enable_segmentation_rendering()
            background = renderer.render()[..., 0] < 0  # (height, width): geom id -1 where nothing is drawn
            renderer.disable_segmentation_rendering()
            return np.where(background[..., None], sky, image)

        windows = [range(first_step[tile], end_step[tile], stride) for tile in range(num_tiles)]
        if args.sequential:  # (tile, step) pairs, one tile after the other
            frames = [[(tile, step)] for tile in range(num_tiles) for step in windows[tile]]
        else:  # all the tiles together, as long as the shortest window
            length = min(len(window) for window in windows)
            frames = [[(tile, windows[tile][k]) for tile in range(num_tiles)] for k in range(length)]
        for frame, views in enumerate(frames):
            tiles = [tile_image(tile, step) for tile, step in views]
            if args.sequential:
                image = tiles[0]
            else:
                rows = [np.concatenate(tiles[i : i + columns], 1) for i in range(0, num_tiles, columns)]
                image = np.concatenate(rows, 0)
            Image.fromarray(image).save(os.path.join(frames_dir, f"{frame:05d}.png"))
        pattern, ffmpeg = os.path.join(frames_dir, "%05d.png"), ffmpeg_executable()
        if args.out.endswith(".gif"):
            palette = os.path.join(frames_dir, "palette.png")
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", pattern,
                            "-vf", "palettegen=max_colors=128", palette], check=True)  # fmt: skip
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", pattern,
                            "-i", palette, "-lavfi", "paletteuse=dither=bayer:bayer_scale=4", args.out],
                           check=True)  # fmt: skip
        else:
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", pattern,
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out], check=True)  # fmt: skip
    print(f"wrote {args.out}: {num_tiles} tiles, {frame + 1} frames")


def main():
    args = tyro.cli(RenderStairsArgs)
    assert set(args.directions) <= {"up", "down"}, "--directions: up and / or down"
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    qpos, model = record(args)
    render(args, qpos, model)


if __name__ == "__main__":
    main()
