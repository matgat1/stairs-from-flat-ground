"""Run configuration: presets, YAML round trip, base configs."""

import dataclasses
import os

import yaml

from stairs_from_flat_ground.config import PRESETS, TrainCfg, load_config, save_config


def test_presets_round_trip(tmp_path):
    for name, (_, cfg) in PRESETS.items():
        path = str(tmp_path / f"{name}.yaml")
        save_config(cfg, path)
        assert load_config(path) == cfg
    assert PRESETS["flat"][1].num_velocity_envs > 0 and not PRESETS["flat"][1].policy.reference_skip
    assert PRESETS["stairs"][1].use_terrain


def test_missing_fields_take_defaults(tmp_path):
    path = str(tmp_path / "config.yaml")
    save_config(TrainCfg(), path)
    with open(path) as file:
        plain = yaml.safe_load(file)
    del plain["policy"]["goal_stride"]
    with open(path, "w") as file:
        yaml.safe_dump(plain, file)
    assert load_config(path).policy.goal_stride == 1


def test_base_config(monkeypatch, tmp_path):
    """``train.py --base-config``: the file's configuration with only the given fields changed."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.syspath_prepend(os.path.join(root, "scripts"))
    from train import parse_config

    path = str(tmp_path / "config.yaml")
    save_config(PRESETS["stairs"][1], path)
    base = load_config(path)
    assert parse_config(["--base-config", path]) == base
    changed = parse_config([f"--base-config={path}", "--name", "test", "--policy.decoder-scan"])
    policy = dataclasses.replace(base.policy, decoder_scan=True)
    assert changed == dataclasses.replace(base, name="test", policy=policy)
    assert parse_config(["stairs", "--iterations", "5"]).iterations == 5
