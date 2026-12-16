"""Experiment runners shared by the CLI commands and ``pace run <experiment.yaml>``.

Each runner takes a validated config (``pace.config``), writes a run folder (``pace.runs``)
and returns a small dict of outputs. Add a runner here and to ``pace.config.EXPERIMENTS``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from pace.config import (
    GaitCheckConfig,
    Go1FinetuneConfig,
    JobRoutesConfig,
    SacFinetuneConfig,
    SacTrainConfig,
    TerrainWalkConfig,
    WalkLogConfig,
    to_dict,
)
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


def _sac_train_job(job: tuple) -> list[dict]:
    """Module-level so worker processes can run it."""
    from pace.train.sac import train_sac

    out_dir, kwargs = job
    return train_sac(out_dir, **kwargs)


def summarize_curve(rows: list[dict], by=("load",)):
    """Last evaluation of every seed, averaged over seeds: one row per load."""
    import pandas as pd

    df = pd.DataFrame(rows)
    last = df[df["step"] == df.groupby("seed")["step"].transform("max")]
    return last.groupby(list(by), as_index=False).agg(
        seeds=("seed", "nunique"),
        step=("step", "mean"),
        eval_return=("eval_return", "mean"),
        speed_mps=("speed_mps", "mean"),
        fell_frac=("fell_frac", "mean"),
    )


def _curve_markdown(title: str, summary) -> str:
    lines = [f"# {title}", "", "Simulation only, PRELIMINARY. Last evaluation, mean over seeds.",
             "", "| load | seeds | step | eval return | speed (m/s) | fell |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for r in summary.itertuples():
        lines.append(f"| {100 * r.load:.0f} % | {r.seeds} | {r.step:.0f} | {r.eval_return:.1f} "
                     f"| {r.speed_mps:.3f} | {100 * r.fell_frac:.0f} % |")  # fmt: skip
    return "\n".join(lines) + "\n"


def _finish_curve(run: Path, rows: list[dict], title: str, elapsed: float, echo, **extra) -> dict:
    import pandas as pd

    pd.DataFrame(rows).to_csv(run / "curve.csv", index=False)
    text = _curve_markdown(title, summarize_curve(rows))
    (run / "summary.md").write_text(text)
    echo(text)
    outputs = {"curve": run / "curve.csv", "summary_md": run / "summary.md"}
    finish_run(run, outputs, evaluations=len(rows), train_seconds=round(elapsed, 2), **extra)
    echo(f"Results in {run}  (simulation only)")
    return {"run": run, **outputs}


def run_sac_train(cfg: SacTrainConfig, echo=print) -> dict:
    from pace.parallel import map_jobs

    seeds = list(range(cfg.seeds))
    run = start_run("sac_train", to_dict(cfg), seeds=seeds)
    log.info("sac train -> %s", run)
    kwargs = dict(robot=cfg.robot, loads=cfg.loads, eval_loads=cfg.eval_loads, steps=cfg.steps,
                  eval_every=cfg.eval_every, eval_episodes=cfg.eval_episodes,
                  start_steps=cfg.start_steps, width=cfg.width)  # fmt: skip
    t0 = time.perf_counter()
    jobs = [(run / f"seed_{s}", {**kwargs, "seed": s}) for s in seeds]
    rows = [r for seed_rows in map_jobs(_sac_train_job, jobs, cfg.workers) for r in seed_rows]
    title = f"SAC base walker: {cfg.robot}, trained at loads {cfg.loads}, {cfg.steps} steps"
    return _finish_curve(run, rows, title, time.perf_counter() - t0, echo)


def _sac_finetune_job(job: tuple) -> list[dict]:
    from pace.train.finetune import finetune

    base_ckpt, kwargs = job
    return finetune(base_ckpt, **kwargs)[1]


def newest_run(name: str) -> Path:
    """The newest ``runs/*_<name>`` folder (run folders sort by their timestamp)."""
    import os

    from pace.paths import RUNS

    found = sorted(Path(os.environ.get("PACE_RUNS", RUNS)).glob(f"*_{name}*"))
    if not found:
        raise FileNotFoundError(f"no {name} run found; run its experiment first")
    return found[-1]


def run_sac_finetune(cfg: SacFinetuneConfig, echo=print) -> dict:
    import yaml

    from pace.parallel import map_jobs

    base = Path(cfg.base) if cfg.base else newest_run("sac_train")
    ckpts = sorted(base.glob("seed_*/checkpoint.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no seed_*/checkpoint.pt in {base}")
    robot = yaml.safe_load((base / "config.yaml").read_text())["robot"]
    seeds = [int(c.parent.name.split("_")[1]) for c in ckpts]
    run = start_run("sac_finetune", {**to_dict(cfg), "base": str(base)}, seeds=seeds)
    log.info("sac finetune -> %s", run)
    kwargs = dict(loads=cfg.stages, budget=cfg.stage_steps, robot=robot, frac=cfg.stop_frac,
                  unloaded_every=cfg.unloaded_every, eval_every=cfg.eval_every,
                  eval_episodes=cfg.eval_episodes, start_steps=cfg.start_steps)  # fmt: skip
    t0 = time.perf_counter()
    jobs = [
        (c, {**kwargs, "seed": s, "out_dir": run / f"seed_{s}"})
        for c, s in zip(ckpts, seeds, strict=True)
    ]
    rows = [r for seed_rows in map_jobs(_sac_finetune_job, jobs, cfg.workers) for r in seed_rows]
    title = f"SAC load fine-tune: {robot}, stages {cfg.stages}, stop at {cfg.stop_frac:.0%}"
    return _finish_curve(run, rows, title, time.perf_counter() - t0, echo, base_run=base.name)


def run_go1_finetune(cfg: Go1FinetuneConfig, echo=print) -> dict:
    import pandas as pd

    from pace.play import fetch_quincy_window
    from pace.train.go1_ppo import finetune_go1

    window = fetch_quincy_window()  # hack: stand-in until pace.terrain.lidar.read_window (Henry)
    run = start_run("go1_finetune", to_dict(cfg), seeds=[cfg.seed])
    log.info("go1 finetune -> %s", run)
    t0 = time.perf_counter()
    kw = {k: v for k, v in to_dict(cfg).items() if k != "job"}
    if cfg.job:  # the job's corridor and both routes, in one file the workers can read
        from pace.play import quincy_job
        from pace.train.go1_ppo import save_routes

        made = {r: quincy_job(cfg.job, r) for r in ("least_cost", "shortest")}
        tile = max((t for t, _, _ in made.values()), key=lambda t: t.size_m)
        kw["routes_file"] = str(save_routes(run / "routes.npz", tile,
                                            {r: xy for r, (_, xy, _) in made.items()}))  # fmt: skip
    rows = finetune_go1(run, window, echo=echo, **kw)
    df = pd.DataFrame(rows)
    first, last = df[df.iteration == df.iteration.min()], df[df.iteration == df.iteration.max()]
    lines = ["# Go1 PPO fine-tune on Quincy patches with payload", "",
             "Simulation only, PRELIMINARY. Held-out Quincy patches (not used in training), "
             "forward command 0.8 m/s, 20 s, clean sensors.", "",
             "| load | fell before | fell after | distance before (m) | distance after (m) |",
             "|---|---|---|---|---|"]  # fmt: skip
    for (_, a), (_, b) in zip(first.iterrows(), last.iterrows(), strict=True):
        lines.append(
            f"| {100 * a.load:.0f} % | {100 * a.fell_frac:.0f} % | "
            f"{100 * b.fell_frac:.0f} % | {a.distance_m:.1f} | {b.distance_m:.1f} |"
        )
    (run / "summary.md").write_text("\n".join(lines) + "\n")
    echo("\n".join(lines))
    outputs = {"curve": run / "curve.csv", "summary_md": run / "summary.md",
               "walker": run / "go1_finetuned.pt"}  # fmt: skip
    finish_run(run, outputs, train_seconds=round(time.perf_counter() - t0, 1))
    echo(f"Results in {run}  (simulation only)")
    return {"run": run, **outputs}


RUNNERS = {
    "go1_finetune": run_go1_finetune,
    "sac_train": run_sac_train,
    "sac_finetune": run_sac_finetune,
    "job_routes": run_job_routes,
    "gait_check": run_gait_check,
    "walk_log": run_walk_log,
    "terrain_walks": run_terrain_walks,
}
