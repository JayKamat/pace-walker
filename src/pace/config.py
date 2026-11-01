"""Configs: the repo's YAML files and experiment settings as validated dataclasses.

    cfg = load_experiment("configs/experiments/walk_log.yaml", ["workers=4", "seeds=10"])

An experiment file looks like::

    experiment: walk_log        # which runner (see EXPERIMENTS)
    params:                     # fields of that runner's config class
      presets: [slow, medium, fast]
      loads: [0.0, 0.2, 0.4]

Unknown keys are an error, so a typo never silently falls back to a default.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from pace.paths import REPO_ROOT

PRESETS = ("slow", "medium", "fast")


def configs_dir() -> Path:
    """``$PACE_CONFIGS``, else the repo's ``configs/``, else the copy shipped in the wheel."""
    env = os.environ.get("PACE_CONFIGS")
    if env:
        return Path(env)
    repo = REPO_ROOT / "configs"
    if repo.is_dir():
        return repo
    return Path(__file__).parent / "_configs"


def load_yaml(name: str) -> dict:
    """Read ``configs/<name>.yaml`` (e.g. ``metrics``, ``sites``, ``prices``)."""
    path = configs_dir() / f"{name}.yaml"
    with open(path) as f:
        return yaml.safe_load(f) or {}


@dataclass
class GaitCheckConfig:
    """``pace gait-check``: the stock trot over presets x payloads x seeds on flat ground."""

    presets: list[str] = field(default_factory=lambda: list(PRESETS))
    payloads: list[float] = field(default_factory=lambda: [0.0, 0.2, 0.4])
    seeds: int = 5
    steps: int = 1000
    video: bool = False
    log_steps: bool = False
    workers: int = 1
    robot: str = "leaper"
    walker: str = "cpg"

    def validate(self) -> None:
        _check_common(self.seeds, self.steps, self.workers, self.robot, self.walker)
        _check_loads(self.payloads)


@dataclass
class WalkLogConfig:
    """``pace walk-log``: WalkRecord rows for presets x loads x seeds into the walk table."""

    presets: list[str] = field(default_factory=lambda: list(PRESETS))
    loads: list[float] = field(default_factory=lambda: [0.0, 0.2, 0.4])
    seeds: int = 5
    steps: int = 1000
    workers: int = 1
    robot: str = "leaper"
    walker: str = "cpg"
    out: str = ""  # walk table folder; default data/processed/walks

    def validate(self) -> None:
        _check_common(self.seeds, self.steps, self.workers, self.robot, self.walker)
        _check_loads(self.loads)


EXPERIMENTS: dict[str, type] = {"gait_check": GaitCheckConfig, "walk_log": WalkLogConfig}


def _check_common(seeds, steps, workers, robot, walker) -> None:
    from pace.registry import ROBOTS, WALKERS

    if seeds < 1 or steps < 1 or workers < 1:
        raise ValueError("seeds, steps and workers must all be >= 1")
    if robot not in ROBOTS:
        raise ValueError(f"unknown robot {robot!r}; registered: {ROBOTS.names()}")
    if walker not in WALKERS:
        raise ValueError(f"unknown walker {walker!r}; registered: {WALKERS.names()}")


def _check_loads(loads) -> None:
    if not loads or any(not 0.0 <= x <= 0.4 for x in loads):
        raise ValueError("loads must be within 0-0.4 of body mass (deck slide 19)")


def from_dict(cls: type, data: dict):
    """Build and validate ``cls`` from a dict; unknown keys raise ValueError."""
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(
            f"unknown {cls.__name__} keys: {sorted(unknown)}; allowed: {sorted(known)}"
        )
    cfg = cls(**data)
    cfg.validate()
    return cfg


def parse_overrides(overrides: list[str] | None) -> dict:
    """``["workers=4", "loads=[0, 0.2]"]`` -> ``{"workers": 4, "loads": [0, 0.2]}``."""
    out = {}
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} must look like key=value")
        out[key.strip()] = yaml.safe_load(value)
    return out


def load_experiment(path: str | Path, overrides: list[str] | None = None) -> tuple[str, object]:
    """Read an experiment YAML, apply ``key=value`` overrides, return (experiment name, config)."""
    with open(path) as f:
        doc = yaml.safe_load(f) or {}
    name = doc.get("experiment")
    if name not in EXPERIMENTS:
        raise ValueError(f"{path}: 'experiment' must be one of {sorted(EXPERIMENTS)}")
    params = {**(doc.get("params") or {}), **parse_overrides(overrides)}
    return name, from_dict(EXPERIMENTS[name], params)


def to_dict(cfg) -> dict:
    return asdict(cfg)
