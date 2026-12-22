"""Locations of the robot model, the reference motions and the run directories (all under the repository root).

$STAIRS_DATA overrides the motion data directory.
"""

from __future__ import annotations

import os

REPOSITORY_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Root of the repository (pyproject.toml)."""
ASSETS_DIR = os.path.join(REPOSITORY_DIR, "assets")
"""Robot descriptions (assets/unitree_r1: Unitree's public R1 model)."""
DATA_DIR = os.environ.get("STAIRS_DATA") or os.path.join(REPOSITORY_DIR, "data")
"""Reference motions (not distributed, see data/README.md)."""
LOGS_DIR = os.path.join(REPOSITORY_DIR, "logs")
"""Run directories: logs/<YYYY-MM-DD_HHMM>_<name>/."""
