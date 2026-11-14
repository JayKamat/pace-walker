"""One logged walk: run a walker on a tile with a load and record the outcome.

Deck: slide 11 (module contract), slide 13 (walk table), slide 20 (what a walk records).
Every walk the project runs goes through ``walk``, so ``WalkRecord`` (in ``pace.core``) is the
shared contract with ``pace.data`` (Henry). Metric definitions live in ``configs/metrics.yaml``.

``walk`` runs on the flat floor (tile "flat", heading 0) or on a ``HeightTile`` at any of the
8 headings, with any registered robot and walker (built-ins: robots "leaper" and
"leaper_phys", walkers "cpg:<preset>" and "sac:<checkpoint file>").
TODO (Henry + Jay): tiles by site name once ``load_site`` exists.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from pace.core.types import WalkRecord
from pace.parallel import map_jobs
from pace.registry import ROBOTS, WALKERS
from pace.sim.episode import run_episode
from pace.sim.heightfield import HEADINGS_DEG, HeightTile, oriented, synth_tile

__all__ = ["WalkRecord", "walk", "walk_grid", "walk_terrain_grid", "write_walks", "make_walk_id"]

G = 9.81
FLAT = "flat"
MAX_STEPS = 1000  # 50 s at 0.05 s per control step


def _parse_walker(walker: str) -> tuple[str, str]:
    """``"cpg:medium"`` -> ("cpg", "medium"). A bare preset name means the CPG trot."""
    kind, _, setting = walker.partition(":") if ":" in walker else ("cpg", "", walker)
    if kind not in WALKERS:
        raise NotImplementedError(
            f"walker {kind!r} is not registered (have: {', '.join(WALKERS.names())})"
        )
    return kind, setting


def make_walk_id(site: str, tile_id: str, seed: int, config: dict) -> str:
    """site:tile:seed:<8-char hash of the config> (deck slide 13)."""
    h = hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    return f"{site}:{tile_id}:{seed}:{h}"


def walk(
    tile,
    heading,
    load_frac: float,
    walker,
    seed: int,
    max_steps: int = MAX_STEPS,
    robot: str = "leaper",
) -> WalkRecord:
    """Walk ``walker`` across ``tile`` at ``heading`` carrying ``load_frac`` (deck slide 11).

    ``tile`` is ``"flat"`` (the model's own floor, heading 0 only) or a ``HeightTile``;
    ``heading`` is in degrees, one of the 8 compass steps on a tile (0 = tile +x, 90 = +y);
    ``walker`` is ``"<kind>:<setting>"``, e.g. ``"cpg:medium"``; ``robot`` a registered robot.
    A tile walk ends at a fall, at ``max_steps``, or when the robot reaches the far side.
    Formulas from deck slide 20: E = sum |tau * omega| * dt, CoT = E / (M g d), v = d / t_end.
    """
    terrain = None
    if isinstance(tile, HeightTile):
        if heading not in HEADINGS_DEG:
            raise ValueError(f"heading must be one of {HEADINGS_DEG}")
        terrain = oriented(tile, heading)
        site, tile_id = tile.site, tile.tile_id
    elif tile == FLAT:
        if heading != 0:
            raise NotImplementedError("on the flat floor the trot only walks along +x (0)")
        site = tile_id = FLAT
    else:
        raise NotImplementedError(
            "named site tiles come with pace.terrain.load_site; pass a HeightTile or 'flat'"
        )
    if not 0.0 <= load_frac <= 0.4:
        raise ValueError("load_frac must be within 0-0.4 (deck slide 19)")
    kind, setting = _parse_walker(walker)

    make = ROBOTS.get(robot)
    env, info = make(load_frac, terrain=terrain) if terrain is not None else make(load_frac)
    try:
        w = WALKERS.get(kind)(env, setting)
        res = run_episode(
            env, w, seed, max_steps, max_distance_m=getattr(info, "runway_m", float("inf"))
        )
    finally:
        env.close()
    dist = res.distance_m
    mass = info.total_mass_kg + info.payload_kg
    config = {"walker": kind, "preset": setting, "load_frac": load_frac, "heading": heading,
              "max_steps": max_steps}  # fmt: skip
    if robot != "leaper":  # keep ids of existing Leaper walks unchanged
        config["robot"] = robot
    return WalkRecord(
        walk_id=make_walk_id(site, tile_id, seed, config),
        site=site,
        tile_id=tile_id,
        terrain_class=None,
        heading_deg=float(heading),
        load_frac=float(load_frac),
        walker=kind,
        gait=json.dumps(w.settings()),
        seed=int(seed),
        fell=res.fell,
        t_end_s=res.t_end_s,
        distance_m=dist,
        speed_mps=dist / res.t_end_s,
        energy_J=res.energy_J,
        cot=res.energy_J / (mass * G * dist) if dist > 0 else float("nan"),
    )


def _walk_job(job: tuple) -> WalkRecord:
    """Module-level so worker processes can run it."""
    return walk(*job)


def walk_grid(
    presets,
    loads,
    seeds,
    max_steps: int = MAX_STEPS,
    workers: int = 1,
    robot: str = "leaper",
    walker: str = "cpg",
) -> list[WalkRecord]:
    """Every setting x load x seed on flat ground, in that order, over ``workers`` processes."""
    jobs = [
        (FLAT, 0, float(load), f"{walker}:{p}", int(s), max_steps, robot)
        for p in presets
        for load in loads
        for s in seeds
    ]
    return map_jobs(_walk_job, jobs, workers)


def _terrain_job(job: tuple) -> WalkRecord:
    """Builds the tile inside the worker, so only a few numbers cross the process boundary."""
    slope, rough, step, tile_seed, heading, load, walker, seed, max_steps, robot = job
    tile = synth_tile(slope, rough, step, seed=tile_seed)
    return walk(tile, heading, load, walker, seed, max_steps, robot)


def walk_terrain_grid(
    slopes,
    roughness,
    steps_m,
    headings,
    loads,
    presets,
    seeds,
    max_steps: int = 400,
    workers: int = 1,
    robot: str = "leaper_phys",
    walker: str = "cpg",
    tile_seed: int = 0,
) -> list[WalkRecord]:
    """Every made-up tile (slope x roughness x step) x heading x load x preset x seed.

    Tiles rise towards heading 0, so heading 0 is straight uphill, 180 downhill, 90 / 270
    across the slope.
    """
    jobs = [
        (float(sl), float(r), float(st), tile_seed, int(h), float(load), f"{walker}:{p}", int(s),
         max_steps, robot)
        for sl in slopes for r in roughness for st in steps_m
        for h in headings for load in loads for p in presets for s in seeds
    ]  # fmt: skip
    return map_jobs(_terrain_job, jobs, workers)


def write_walks(records: list[WalkRecord], root: Path, part: str) -> list[Path]:
    """Append records to a site-partitioned walk table: ``root/site=<site>/part-<part>.parquet``.

    Each run adds new part files and never rewrites old ones. Read everything back with DuckDB:
    ``read_parquet('<root>/*/*.parquet', hive_partitioning = true)``.
    """
    import pandas as pd

    df = pd.DataFrame([asdict(r) for r in records])
    paths = []
    for site, g in df.groupby("site", sort=False):
        d = Path(root) / f"site={site}"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"part-{part}.parquet"
        g.drop(columns=["site"]).to_parquet(path, index=False)
        paths.append(path)
    return paths
