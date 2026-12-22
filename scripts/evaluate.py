"""Evaluate the motion tracking of a run's checkpoints: ``uv run python scripts/evaluate.py --run-dir <run> [--watch]``.

Results: ``eval.csv`` (one row per checkpoint), ``ckpt_*_eval.json`` (per clip), TensorBoard ``eval/``. With
``--randomize`` the files get a tag (``eval_<tag>.csv``, ``ckpt_*_eval_<tag>.json``, TensorBoard ``eval_<tag>/``) and
the run's own results are left untouched.
"""

from __future__ import annotations

import dataclasses
import glob
import json
import os
import time
from dataclasses import dataclass

import torch
import tyro

from stairs_from_flat_ground.config import load_config


@dataclass
class EvaluateArgs:
    run_dir: str
    watch: bool = False
    """Score new checkpoints as they appear; stop once the training has ended (train_done) and every checkpoint is
    scored."""
    checkpoint: str | None = None
    """Evaluate this checkpoint only (results printed, and saved as json when tagged)."""
    record: str | None = None
    """With --checkpoint: save the trajectories (npz) for rendering."""
    motion_dir: str | None = None
    """Other clips than the run's."""
    randomize: bool = False
    """Under the run's training randomization and observation noise (exact starts)."""
    repeats: int = 1
    """Rollouts per clip (with --randomize)."""
    every: int = 1
    """Evaluate every n-th checkpoint."""
    seed: int = 0
    strike_force: float | None = None
    """Count the foot strikes on vertical faces of the terrain (per clip in the result): stumble force above this many
    robot weights (0.05 as in evaluate_stairs.py); None: off."""


def main():
    args = tyro.cli(EvaluateArgs)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    config_path = os.path.join(args.run_dir, "config.yaml")
    while args.watch and not os.path.exists(config_path):  # started with the training: wait for its config
        time.sleep(2)
    cfg = load_config(config_path)
    from stairs_from_flat_ground.components import build_components
    from stairs_from_flat_ground.eval.evaluator import Evaluator

    tag = f"dr-x{args.repeats}" if args.randomize else ""
    components = build_components(cfg, motion_dir=args.motion_dir)
    evaluator = Evaluator(components, randomize=args.randomize, repeats=args.repeats, strike_force=args.strike_force)
    policy = components.policy
    num_clips = components.motion.num_clips

    def evaluate(path: str, record: str | None = None):
        checkpoint = torch.load(path, map_location=cfg.device, weights_only=False)
        policy.load_state_dict(checkpoint["policy"])
        return checkpoint, evaluator.evaluate(policy, record)

    if args.checkpoint:
        _, result = evaluate(args.checkpoint, args.record)
        summary = {k: v for k, v in dataclasses.asdict(result).items() if k != "per_clip_return"}
        print(json.dumps(summary, indent=1))
        if tag and args.record is None:
            with open(args.checkpoint.replace(".pt", f"_eval_{tag}.json"), "w") as file:
                json.dump(dataclasses.asdict(result), file, indent=1)
        return

    csv_path = os.path.join(args.run_dir, f"eval_{tag}.csv" if tag else "eval.csv")
    json_suffix, tensorboard_prefix = (f"_eval_{tag}.json", f"eval_{tag}") if tag else ("_eval.json", "eval")
    scored = set()
    if os.path.exists(csv_path):
        with open(csv_path) as file:
            scored = {int(line.split(",")[0]) for line in file.read().strip().splitlines()[1:]}
    else:
        with open(csv_path, "w") as file:
            file.write("iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n")
    from torch.utils.tensorboard import SummaryWriter

    tensorboard = SummaryWriter(args.run_dir, filename_suffix=".eval")
    while True:
        checkpoints = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))[:: args.every]
        todo = [path for path in checkpoints if int(os.path.basename(path)[5:11]) not in scored]
        for path in todo:
            iteration = int(os.path.basename(path)[5:11])
            start = time.time()
            checkpoint, result = evaluate(path)
            with open(csv_path, "a") as file:
                file.write(
                    f"{iteration},{checkpoint['wall_time'] / 3600:.4f},{checkpoint['saved_at']},"
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')},{result.normalized_return:.4f},"
                    f"{result.frame_weighted_return:.4f},{result.num_failed},{'|'.join(result.failed_clips)}\n"
                )
            with open(path.replace(".pt", json_suffix), "w") as file:
                json.dump(dataclasses.asdict(result), file, indent=1)
            print(
                f"[eval] it {iteration} ({checkpoint['wall_time'] / 3600:.2f} h): normalized return "
                f"{result.normalized_return:.4f}, failed {result.num_failed}/{evaluator.num_rollouts} "
                f"({time.time() - start:.0f} s)",
                flush=True,
            )
            tensorboard.add_scalar(f"{tensorboard_prefix}/norm_return", result.normalized_return, iteration)
            tensorboard.add_scalar(
                f"{tensorboard_prefix}/norm_return_frame_weighted", result.frame_weighted_return, iteration
            )
            tensorboard.add_scalar(f"{tensorboard_prefix}/failed_clips", result.num_failed, iteration)
            tensorboard.add_scalar(f"{tensorboard_prefix}/failed_fraction", result.num_failed / num_clips, iteration)
            tensorboard.flush()
            scored.add(iteration)
        if not args.watch:
            break
        if os.path.exists(os.path.join(args.run_dir, "train_done")) and not todo:
            print("[eval] training finished and every checkpoint is scored", flush=True)
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
