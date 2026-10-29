"""Standard folders, so every module reads and writes in the same places."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("PACE_DATA", REPO_ROOT / "data"))
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
RUNS = Path(os.environ.get("PACE_RUNS", REPO_ROOT / "runs"))
CONFIGS = REPO_ROOT / "configs"


def ensure_dirs() -> None:
    for p in (RAW, INTERIM, PROCESSED, RUNS):
        p.mkdir(parents=True, exist_ok=True)
