"""Run folders: every command writes ``runs/<timestamp>_<name>/`` with what made its results.

    run = start_run("walk_log", cfg_dict, seeds=[0, 1, 2])
    ... write outputs into run ...
    finish_run(run, {"walks": "data/processed/walks/site=flat/part-....parquet"})

Each folder holds ``config.yaml`` (the exact settings) and ``manifest.json`` (git commit and
whether the tree was dirty, package versions, Python, platform, seeds, outputs, timings), so
any number in a report can be traced back to the command and code that produced it.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import yaml

from pace.paths import REPO_ROOT, RUNS

PACKAGES = ("pace", "mujoco", "gymnasium", "numpy", "pandas", "torch", "scikit-learn")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip()
    except Exception:
        return None


def _versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def start_run(name: str, config: dict, seeds=None, root: Path | None = None) -> Path:
    """Create the run folder and write its config and manifest. Returns the folder."""
    started = datetime.now()
    root = root or Path(os.environ.get("PACE_RUNS", RUNS))  # read now, so tests can redirect
    run = Path(root) / f"{started:%Y%m%d_%H%M%S}_{name}"
    suffix = 1
    while run.exists():  # two runs in the same second
        run = run.with_name(f"{run.name}_{suffix}")
        suffix += 1
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    manifest = {
        "name": name,
        "run_id": run.name,
        "started": started.isoformat(timespec="seconds"),
        "command": " ".join(Path(sys.argv[0]).name.split() + sys.argv[1:]),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "packages": _versions(),
        "seeds": list(seeds) if seeds is not None else None,
        "label": "simulation only",
        "outputs": {},
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return run


def finish_run(run: Path, outputs: dict, **extra) -> dict:
    """Record outputs (paths are stored relative to the repo when possible) and the end time."""
    path = Path(run) / "manifest.json"
    manifest = json.loads(path.read_text())
    rel = {}
    for k, v in outputs.items():
        p = Path(v) if isinstance(v, (str, Path)) else None
        if p is not None and p.is_absolute() and p.is_relative_to(REPO_ROOT):
            v = str(p.relative_to(REPO_ROOT))
        rel[k] = str(v) if isinstance(v, Path) else v
    manifest["outputs"].update(rel)
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    manifest.update(extra)
    path.write_text(json.dumps(manifest, indent=2))
    return manifest
