"""Experiment runners shared by the CLI commands and ``pace run <experiment.yaml>``.

Each runner takes a validated config (``pace.config``), writes a run folder (``pace.runs``)
and returns a small dict of outputs. Add a runner here and to ``pace.config.EXPERIMENTS``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from pace.config import GaitCheckConfig, JobRoutesConfig, TerrainWalkConfig, WalkLogConfig, to_dict
from pace.runs import finish_run, start_run

log = logging.getLogger(__name__)


def run_gait_check(cfg: GaitCheckConfig, echo=print) -> dict:
    from pace.gait import cpg_check

    if cfg.video:
        cpg_check._use_gl_for_video()
    seeds = list(range(cfg.seeds))
    run = start_run("gait_check", to_dict(cfg), seeds=seeds)
    log.info("gait check -> %s", run)
    t0 = time.perf_counter()
    step_log: list | None = [] if cfg.log_steps else None
    rows = cpg_check.run_grid(
        cfg.presets, cfg.payloads, seeds, cfg.steps, step_log=step_log,
        workers=cfg.workers, robot=cfg.robot, walker=cfg.walker,
    )  # fmt: skip
    elapsed = time.perf_counter() - t0
    echo(cpg_check.write_outputs(rows, run, cfg.steps))
    outputs = {"results": run / "results.csv", "summary": run / "summary.md"}
    if step_log is not None:
        outputs["steps"] = cpg_check.write_step_log(step_log, run)
        echo(f"step log: {outputs['steps']} ({len(step_log)} rows)")
    if cfg.video:
        for p in cpg_check.record_videos(cfg.presets, run, cfg.steps):
            outputs[f"video_{p.stem}"] = p
            echo(f"video: {p}")
    finish_run(run, outputs, episodes=len(rows), grid_seconds=round(elapsed, 2))
    echo(f"Results in {run}  ({len(rows)} episodes in {elapsed:.1f} s, {cfg.workers} worker(s))")
    return {"run": run, **outputs}


def run_walk_log(cfg: WalkLogConfig, echo=print) -> dict:
    import pandas as pd

    from pace.paths import PROCESSED
    from pace.sim.rollout import walk_grid, write_walks

    seeds = list(range(cfg.seeds))
    run = start_run("walk_log", to_dict(cfg), seeds=seeds)
    t0 = time.perf_counter()
    records = walk_grid(
        cfg.presets, cfg.loads, seeds, cfg.steps,
        workers=cfg.workers, robot=cfg.robot, walker=cfg.walker,
    )  # fmt: skip
    elapsed = time.perf_counter() - t0
    root = Path(cfg.out) if cfg.out else PROCESSED / "walks"
    parts = write_walks(records, root, part=run.name)
    df = pd.DataFrame([r.__dict__ for r in records])
    summary = df.groupby(["walker", "gait", "load_frac"], sort=False).agg(
        walks=("walk_id", "size"),
        falls=("fell", "sum"),
        speed_mps=("speed_mps", "mean"),
        cot=("cot", "mean"),
    )
    echo(summary.round(3).to_string())
    finish_run(run, {f"walks_{i}": p for i, p in enumerate(parts)}, walks=len(records),
               grid_seconds=round(elapsed, 2))  # fmt: skip
    echo(f"{len(records)} walks in {elapsed:.1f} s ({cfg.workers} worker(s)) -> {root}")
    echo(f"Run record in {run}")
    return {"run": run, "walks": parts}


def run_terrain_walks(cfg: TerrainWalkConfig, echo=print) -> dict:
    import pandas as pd

    from pace.paths import PROCESSED
    from pace.sim.rollout import walk_terrain_grid, write_walks

    seeds = list(range(cfg.seeds))
    run = start_run("terrain_walks", to_dict(cfg), seeds=seeds)
    t0 = time.perf_counter()
    records = walk_terrain_grid(
        cfg.slopes, cfg.roughness, cfg.step_heights, cfg.headings, cfg.loads, cfg.presets,
        seeds, cfg.steps, workers=cfg.workers, robot=cfg.robot, walker=cfg.walker,
        tile_seed=cfg.tile_seed,
    )  # fmt: skip
    elapsed = time.perf_counter() - t0
    root = Path(cfg.out) if cfg.out else PROCESSED / "walks"
    parts = write_walks(records, root, part=run.name)
    df = pd.DataFrame([r.__dict__ for r in records])
    summary = df.groupby(["tile_id", "load_frac"], sort=False).agg(
        walks=("walk_id", "size"),
        falls=("fell", "sum"),
        speed_mps=("speed_mps", "mean"),
    )
    summary.round(3).to_csv(run / "summary.csv")
    echo(summary.round(3).to_string())
    finish_run(run, {"summary": run / "summary.csv", **{f"walks_{i}": p for i, p in
               enumerate(parts)}}, walks=len(records), grid_seconds=round(elapsed, 2))  # fmt: skip
    echo(f"{len(records)} walks in {elapsed:.1f} s ({cfg.workers} worker(s)) -> {root}")
    echo(f"Run record in {run}  (simulation only)")
    return {"run": run, "walks": parts}


def summarize_routes(rows: list[dict]):
    """One row per route and gait: means over loads and seeds (the STATUS.md job table)."""
    import pandas as pd

    df = pd.DataFrame(rows)
    out = df.groupby(["route", "gait"], sort=False, as_index=False).agg(
        runs=("seed", "size"),
        reached=("reached", "sum"),
        route_m=("route_m", "mean"),
        time_min=("time_min", "mean"),
        falls=("falls", "mean"),
        stalls=("stalls", "mean"),
        unaided_frac=("unaided_frac", "mean"),
    )
    order = {"least_cost": 0, "shortest": 1, "stock": 0, "balance": 1, "terrain_gait": 2}
    key = out["route"].map(order) * 10 + out["gait"].map(order)
    return out.iloc[key.argsort(kind="stable")].reset_index(drop=True)


def routes_markdown(summary, cfg: JobRoutesConfig) -> str:
    lines = [
        f"# Job {cfg.job} routes: {cfg.robot}, loads {cfg.loads}, {cfg.seeds} seed(s) each",
        "",
        "Simulation only, PRELIMINARY. Stand-in planner with an ILLUSTRATIVE slope-to-fall",
        "curve. Means over loads and seeds; after a fall or a 20 s stall the robot is stood up",
        "1 m further along the route, and unaided is the share of the route it walked itself.",
        "",
        "| route | gait | runs | reached | route (m) | time to goal (min) | falls | stalls "
        "| unaided |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary.itertuples():
        lines.append(
            f"| {r.route.replace('_', ' ')} | {r.gait.replace('_', ' ')} | {r.runs} | "
            f"{r.reached}/{r.runs} | {r.route_m:.0f} | {r.time_min:.1f} | {r.falls:.1f} | "
            f"{r.stalls:.1f} | {100 * r.unaided_frac:.0f} % |"
        )
    return "\n".join(lines) + "\n"


def run_job_routes(cfg: JobRoutesConfig, echo=print) -> dict:
    import pandas as pd

    from pace.play import route_grid

    seeds = list(range(cfg.seeds))
    run = start_run("job_routes", to_dict(cfg), seeds=seeds)
    log.info("job routes -> %s", run)
    t0 = time.perf_counter()
    rows = route_grid(
        cfg.job, cfg.routes, cfg.gaits, cfg.loads, seeds, cfg.steps,
        workers=cfg.workers, robot=cfg.robot, preset=cfg.preset,
    )  # fmt: skip
    elapsed = time.perf_counter() - t0
    pd.DataFrame(rows).to_csv(run / "results.csv", index=False)
    summary = summarize_routes(rows)
    summary.round(3).to_csv(run / "summary.csv", index=False)
    text = routes_markdown(summary, cfg)
    (run / "summary.md").write_text(text)
    echo(text)
    outputs = {k: run / f for k, f in (("results", "results.csv"), ("summary", "summary.csv"),
                                       ("summary_md", "summary.md"))}  # fmt: skip
    finish_run(run, outputs, runs=len(rows), grid_seconds=round(elapsed, 2))
    echo(f"{len(rows)} route runs in {elapsed:.1f} s ({cfg.workers} worker(s))")
    echo(f"Results in {run}  (simulation only)")
    return {"run": run, **outputs}


RUNNERS = {
    "job_routes": run_job_routes,
    "gait_check": run_gait_check,
    "walk_log": run_walk_log,
    "terrain_walks": run_terrain_walks,
}
