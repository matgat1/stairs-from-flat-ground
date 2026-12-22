"""Export the velocity policy of a checkpoint as a deployment directory (policy.onnx + env.yaml):

uv run --with onnxruntime python scripts/export_policy.py <run>/ckpt_007000.pt --out <run>/deploy/<name>
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

import torch
import tyro

from stairs_from_flat_ground.config import TrainCfg, load_config


@dataclass
class VelocityExport:
    """The velocity controller of a velocity-task run."""

    checkpoint: tyro.conf.Positional[str]
    out: str
    stick_vx: float | None = None
    """Stick half-range of vx [m/s]; None: the smaller magnitude of the training range."""
    stick_vy: float | None = None
    """Stick half-range of vy [m/s]; None: the smaller magnitude of the training range."""
    stick_wz: float | None = None
    """Stick half-range of wz [rad/s]; None: the smaller magnitude of the training range."""
    deadzone: float = 0.1
    """Commands below this (each component) are zero: the policy does not track |v| < ~0.2 m/s."""


def load_run(checkpoint_path: str) -> tuple[TrainCfg, dict]:
    """The run's config (on the CPU: no simulator is built) and the checkpoint."""
    cfg = load_config(os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "config.yaml"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return dataclasses.replace(cfg, device="cpu"), checkpoint


def main():
    args = tyro.cli(VelocityExport)
    from stairs_from_flat_ground.components import build_components
    from stairs_from_flat_ground.export.velocity_policy import export_velocity_policy

    cfg, checkpoint = load_run(args.checkpoint)
    source = {"checkpoint": os.path.abspath(args.checkpoint), "iteration": checkpoint.get("iteration")}
    assert cfg.num_velocity_envs > 0, f"{args.checkpoint}: not a velocity-task run"
    components = build_components(cfg)
    components.policy.load_state_dict(checkpoint["policy"])
    components.policy.autocast_dtype = None  # fp32 export
    export_velocity_policy(
        components.policy.eval(),
        components.robot,
        components.velocity.cfg,
        args.out,
        (args.stick_vx, args.stick_vy, args.stick_wz),
        args.deadzone,
        source,
        cfg.terrain.height_scan if cfg.use_terrain else None,
    )


if __name__ == "__main__":
    main()
