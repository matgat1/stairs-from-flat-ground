"""Evaluate a velocity policy on the stair terrains: ``uv run python scripts/evaluate_stairs.py --run-dir <run>``.

Success / fall rate, walked distance and foot strikes on the risers per terrain type and level
(``eval.stairs_evaluator``), with a fixed command, nominal model and exact height scan.
"""

from __future__ import annotations

import glob
import os
import time
from dataclasses import dataclass

import torch
import tyro

from stairs_from_flat_ground.config import load_config
from stairs_from_flat_ground.sim.terrain import StairsTerrainCfg


@dataclass
class EvaluateStairsArgs:
    run_dir: str
    """A run with velocity worlds."""
    checkpoint: str | None = None
    """Default: the run's last ckpt_*.pt."""
    terrain: StairsTerrainCfg = StairsTerrainCfg()
    repeats: int = 16
    """Worlds per (terrain type, level)."""
    command: tuple[float, ...] = (0.5, 0.0, 0.0)
    """(vx, vy, wz) held for the whole rollout. Several commands in a row (3 values each, e.g. ``0.35 0 0 0.5 0 0``):
    evaluated one after the other in this process, each from the same random state (same worlds and headings as
    separate runs of this script)."""
    steps: int = 500
    seed: int = 0
    strike_force: float = 0.05
    """A foot strike (a foot running into a riser): stumble force above this many robot weights."""


def main():
    args = tyro.cli(EvaluateStairsArgs)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = load_config(os.path.join(args.run_dir, "config.yaml"))
    assert cfg.num_velocity_envs > 0, "the run has no velocity interface"
    from stairs_from_flat_ground.components import build_components
    from stairs_from_flat_ground.eval.stairs_evaluator import PolicyController, StairsEvaluator

    checkpoint = args.checkpoint or sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))[-1]
    components = build_components(cfg)
    components.policy.load_state_dict(torch.load(checkpoint, map_location=cfg.device, weights_only=False)["policy"])
    components.policy.eval()
    # A run trained on terrains: its own scan geometry
    height_scan = {"height_scan": cfg.terrain.height_scan} if cfg.use_terrain else {}
    assert len(args.command) % 3 == 0, "--command takes 3 values (vx, vy, wz) per command"
    commands = [tuple(args.command[i : i + 3]) for i in range(0, len(args.command), 3)]
    evaluator = StairsEvaluator(
        components, args.terrain, args.repeats, commands[0], args.steps, strike_force=args.strike_force, **height_scan
    )
    # Random state the first evaluation starts from, restored before each command
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    for command in commands:
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        evaluator.command = torch.tensor(command, device=cfg.device)
        start = time.time()
        result = evaluator.evaluate(PolicyController(components))
        torch.cuda.synchronize()
        elapsed = time.time() - start
        print(f"{checkpoint}: {evaluator.num_envs} worlds, {args.steps} steps in {elapsed:.1f} s, command {command}")
        print(result.table(), flush=True)


if __name__ == "__main__":
    main()
