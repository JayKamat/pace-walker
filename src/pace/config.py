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


@dataclass
class TerrainWalkConfig:
    """``pace walk-terrain``: walks on made-up tiles (slope x roughness x step height) at
    several headings and loads, into the walk table under ``site=synth``."""

    slopes: list[float] = field(default_factory=lambda: [0.0, 2.0, 4.0, 6.0])  # degrees
    roughness: list[float] = field(default_factory=lambda: [0.0, 0.005, 0.01])  # RMS meters
    step_heights: list[float] = field(default_factory=lambda: [0.0])  # meters
    headings: list[int] = field(default_factory=lambda: [0, 45, 90, 135, 180, 225, 270, 315])
    loads: list[float] = field(default_factory=lambda: [0.0, 0.2, 0.4])
    presets: list[str] = field(default_factory=lambda: ["medium"])
    seeds: int = 5
    steps: int = 400  # 20 s; a walk also ends when the robot reaches the far side (9 m)
    workers: int = 1
    robot: str = "leaper_phys"
    walker: str = "cpg"
    tile_seed: int = 0
    out: str = ""  # walk table folder; default data/processed/walks

    def validate(self) -> None:
        _check_common(self.seeds, self.steps, self.workers, self.robot, self.walker)
        _check_loads(self.loads)
        if not self.slopes or any(not 0 <= s < 60 for s in self.slopes):
            raise ValueError("slopes must be within 0-60 degrees")
        if not self.roughness or min(self.roughness) < 0:
            raise ValueError("roughness must be >= 0 meters")
        if not self.step_heights or min(self.step_heights) < 0:
            raise ValueError("step_heights must be >= 0 meters")
        if not self.headings or any(h % 45 or not 0 <= h < 360 for h in self.headings):
            raise ValueError("headings must be multiples of 45 within 0-315")
        if not self.presets:
            raise ValueError("presets must not be empty")


@dataclass
class JobRoutesConfig:
    """``pace run configs/experiments/job_routes.yaml``: walk a site job's planned routes to
    the goal with each gait, load and seed (the baseline table for routes and walkers)."""

    job: str = "A"  # a job of the quincy site in configs/sites.yaml
    routes: list[str] = field(default_factory=lambda: ["least_cost", "shortest"])
    gaits: list[str] = field(default_factory=lambda: ["stock", "balance", "terrain_gait"])
    loads: list[float] = field(default_factory=lambda: [0.0, 0.2, 0.4])
    seeds: int = 3
    steps: int = 120_000  # 100 min of simulated time per run, or until the goal
    workers: int = 1
    robot: str = "leaper_phys"
    walker: str = "cpg"
    preset: str = "medium"

    def validate(self) -> None:
        _check_common(self.seeds, self.steps, self.workers, self.robot, self.walker)
        _check_loads(self.loads)
        if self.walker != "cpg":
            raise ValueError("job routes are walked by the cpg trot only (SAC walkers to come)")
        if self.preset not in PRESETS:
            raise ValueError(f"preset must be one of {PRESETS}")
        if not self.routes or set(self.routes) - {"least_cost", "shortest"}:
            raise ValueError("routes must be chosen from least_cost, shortest")
        if not self.gaits or set(self.gaits) - {"stock", "balance", "terrain_gait"}:
            raise ValueError("gaits must be chosen from stock, balance, terrain_gait")
        jobs = load_yaml("sites")["sites"]["quincy"].get("jobs", {})
        if self.job not in jobs:
            raise ValueError(f"unknown job {self.job!r}; configs/sites.yaml has {sorted(jobs)}")


@dataclass
class SacTrainConfig:
    """``pace run configs/experiments/sac_train.yaml``: train the base SAC walker, one run
    per seed, on ``pace.train.env.LoadEnv`` (the load is part of the observation)."""

    robot: str = "leaper_phys"
    loads: list[float] = field(default_factory=lambda: [0.0])  # drawn per training episode
    eval_loads: list[float] = field(default_factory=lambda: [0.0, 0.2, 0.4])
    seeds: int = 3
    steps: int = 1_000_000  # env steps per seed (0.05 s each)
    eval_every: int = 10_000
    eval_episodes: int = 5
    start_steps: int = 5000  # random actions before the policy takes over
    width: int = 256  # units in each of the two hidden layers
    workers: int = 1  # seeds trained side by side

    def validate(self) -> None:
        _check_common(self.seeds, self.steps, self.workers, self.robot, "sac")
        _check_loads(self.loads)
        _check_loads(self.eval_loads)
        if min(self.eval_every, self.eval_episodes, self.width) < 1 or self.start_steps < 0:
            raise ValueError("eval_every, eval_episodes and width must be >= 1, start_steps >= 0")


@dataclass
class SacFinetuneConfig:
    """``pace run configs/experiments/sac_finetune.yaml``: continue each seed of a base run
    through the load stages with the 90 % stop rule (``pace.train.finetune``)."""

    base: str = ""  # a sac_train run folder; empty = the newest runs/*_sac_train
    stages: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.4])
    stage_steps: int = 200_000  # step budget per stage
    stop_frac: float = 0.9
    unloaded_every: int = 5  # 1 episode in this many is unloaded
    eval_every: int = 10_000
    eval_episodes: int = 5
    start_steps: int = 5000  # steps collected with the loaded policy before updates resume
    workers: int = 1

    def validate(self) -> None:
        _check_loads(self.stages)
        if min(self.stage_steps, self.eval_every, self.eval_episodes, self.workers) < 1:
            raise ValueError("stage_steps, eval_every, eval_episodes and workers must be >= 1")
        if not 0 < self.stop_frac <= 1 or self.unloaded_every < 2 or self.start_steps < 0:
            raise ValueError("need 0 < stop_frac <= 1, unloaded_every >= 2, start_steps >= 0")


@dataclass
class Go1FinetuneConfig:
    """``pace run configs/experiments/go1_finetune.yaml``: PPO fine-tune of Playground's Go1
    policy on Quincy lidar patches with a payload drawn per episode (``pace.train.go1_ppo``)."""

    iterations: int = 2000
    num_envs: int = 256  # robots simulated side by side
    workers: int = 14  # processes that step them
    steps_per_env: int = 24  # steps per robot between updates
    loads: list[float] = field(default_factory=lambda: [0.0, 0.4])  # payload range per episode
    flat_share: float = 0.25  # share of robots on flat ground (the rest on Quincy patches)
    patch_m: float = 20.0
    max_p90_deg: float = 30.0  # skip patches steeper than this (quarry cliffs)
    critic_warmup: int = 30
    eval_every: int = 100
    eval_patches: int = 12
    eval_loads: list[float] = field(default_factory=lambda: [0.0, 0.2, 0.4])
    seed: int = 0
    lr: float = 3e-4
    entropy: float = 0.005
    init_std: float = 0.3
    robot: str = "go1"  # go1 or anymal_c
    payload_layout: str = "top"  # top, panniers, top_front, top_high, belly, belly_gyro
    init: str = "pretrained"  # starting walker: Playground's Go1 policy, a .pt, or scratch
    job: str = ""  # a quincy job (e.g. A): some robots train on its routes
    route_share: float = 0.0  # share of robots walking the job's routes
    fall_upright: float = 0.0  # end episodes at this tilt (0.3: route-run fall rule)
    height_scan: bool = False  # the walker also sees the lidar height scan (perception)
    rocks_per_m2: float = 0.0  # made-up rocks on training/test patches (0 = none)
    rocks_max_m: float = 0.15  # tallest rock (m)
    rocks_cluster: int = 0  # rocks per cluster (0 = scattered evenly)
    stress: dict | None = None  # pace.sim.stress.StressRanges fields: random stress per episode
    balance_weight: float = 0.0  # reward weight on the capture-point margin (pace.sim.balance)
    ground: dict | None = None  # pace.sim.ground.GroundRanges fields: random ground per episode
    forward_share: float = 0.0  # share of robots always commanded 0.8 m/s straight ahead
    slip_obs: bool = False  # the walker also feels each foot slip (pace.sim.go1.SLIP_N inputs)
    reflex: dict | None = None  # pace.sim.ground.SlipGovernor fields: the reflex in the loop
    resume: str = ""  # rsl_rl model_<n>.pt of an interrupted run to continue from
    ext_obs: bool = False  # the walker gets the true ground facts (RMA phase 1, pace.adapt)

    def validate(self) -> None:
        # heavy-load studies may go past the project's 0-40 % range, up to twice body mass
        if (
            not self.loads
            or not self.eval_loads
            or min(self.loads + self.eval_loads) < 0
            or max(self.loads + self.eval_loads) > 2.0
        ):
            raise ValueError("loads must be within 0-2.0 of body mass for go1_finetune")
        if self.robot not in ("go1", "go1_go2knee", "go1_xl", "go1_hl", "go1_hl_cool", "anymal_c"):
            raise ValueError(
                "robot must be go1, go1_go2knee, go1_xl, go1_hl, go1_hl_cool or anymal_c"
            )
        if self.robot == "anymal_c" and self.init == "pretrained":
            raise ValueError("the pretrained policy is the Go1's; use init=scratch or a .pt")
        if not 0 <= self.route_share <= 1 or (self.route_share > 0 and not self.job):
            raise ValueError("route_share must be within 0-1 and needs a job")
        if len(self.loads) != 2 or self.loads[0] > self.loads[1]:
            raise ValueError("loads must be [low, high]")
        if not 0 <= self.fall_upright < 1:
            raise ValueError("fall_upright must be within 0-1")
        if min(self.iterations, self.num_envs, self.workers, self.steps_per_env,
               self.eval_every, self.eval_patches) < 1:  # fmt: skip
            raise ValueError(
                "iterations, num_envs, workers, steps_per_env, eval_every and "
                "eval_patches must be >= 1"
            )
        if not 0 <= self.flat_share <= 1:
            raise ValueError("flat_share must be within 0-1")


EXPERIMENTS: dict[str, type] = {
    "go1_finetune": Go1FinetuneConfig,
    "sac_train": SacTrainConfig,
    "sac_finetune": SacFinetuneConfig,
    "job_routes": JobRoutesConfig,
    "gait_check": GaitCheckConfig,
    "walk_log": WalkLogConfig,
    "terrain_walks": TerrainWalkConfig,
}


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
