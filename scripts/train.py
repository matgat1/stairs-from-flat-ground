"""Train a policy. The run directory is logs/<YYYY-MM-DD_HHMM>_<name>/ (a name with a "/" is used as is).

    uv run python scripts/train.py <preset> [--field value ...]                     (presets: stairs, flat)
    uv run python scripts/train.py --base-config <config.yaml> [--field value ...]  (a run's config.yaml)

--help after the preset or the file lists every field."""

from __future__ import annotations

import os
import sys
import time

import torch
import tyro

from stairs_from_flat_ground.config import PRESETS, TrainCfg, load_config, save_config
from stairs_from_flat_ground.paths import LOGS_DIR


def run_directory(cfg: TrainCfg) -> str:
    if cfg.resume:
        return os.path.dirname(os.path.abspath(cfg.resume))
    if "/" in cfg.name:
        return cfg.name
    return os.path.join(LOGS_DIR, f"{time.strftime('%Y-%m-%d_%H%M')}_{cfg.name}")


def parse_config(arguments: list[str]) -> TrainCfg:
    """Preset or file of ``--base-config`` (the first argument), changed by the fields of the command line."""
    if arguments and arguments[0].startswith("--base-config="):
        arguments = ["--base-config", arguments[0].removeprefix("--base-config="), *arguments[1:]]
    if not arguments or arguments[0] != "--base-config":
        assert not any(a.split("=")[0] == "--base-config" for a in arguments), "--base-config: first, without a preset"
        return tyro.extras.overridable_config_cli(PRESETS, args=arguments)
    if len(arguments) < 2:
        raise SystemExit("--base-config: give the path of a config.yaml")
    return tyro.cli(TrainCfg, default=load_config(arguments[1]), args=arguments[2:])


def main():
    cfg = parse_config(sys.argv[1:])
    run_dir = run_directory(cfg)
    if not cfg.resume and os.path.exists(os.path.join(run_dir, "train_log.csv")):
        raise SystemExit(f"{run_dir} already holds a run; choose another name or resume it")
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "train_done")):  # a resumed run goes on
        os.remove(os.path.join(run_dir, "train_done"))
    save_config(cfg, os.path.join(run_dir, "config.yaml"))
    print(f"run directory: {run_dir} | robot: {cfg.robot}", flush=True)

    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from stairs_from_flat_ground.algo.trainer import (
        Trainer,  # after the seed: building the networks draws their weights
    )

    Trainer(cfg, run_dir).run()


if __name__ == "__main__":
    sys.exit(main())
