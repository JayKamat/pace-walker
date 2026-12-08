"""ground: the carrier on ice, mud, sand, gravel, loose rock, grass, puddles, snow, slopes and
the edges between them (pace.ground, pace.sim.ground)."""

from __future__ import annotations

import os

import typer

from pace.cli.app import app, split_list


@app.command()
def ground(
    load_kg: float = typer.Option(110.0, help="Payload on the heavy carrier, kg."),
    before: str = typer.Option("", help="Walker before ground training (.pt); default lidar."),
    after: str = typer.Option("", help="Walker after ground training (.pt); empty: skip."),
    reflex: bool = typer.Option(True, help="Also run each walker with the slip reflex."),
    only: str = typer.Option("", help="Comma list of case names or groups to run."),
    seeds: int = typer.Option(20, help="Walks per case and mode."),
    seconds: float = typer.Option(20.0, help="Length of each walk, s."),
    workers: int = typer.Option(4, help="Parallel workers."),
):
    """Ground trials: falls, speed kept, slip, sinkage, cost of transport and recovery time on
    every ground type, edge layout and slope, before/after ground training and slip reflex."""
    import csv
    import json

    os.environ.setdefault("MUJOCO_GL", "disable")
    from pace.ground import (
        LIDAR_WALKER,
        STATUS,
        Mode,
        cases,
        plot_headline,
        plot_models,
        plot_summary,
        summarize,
        walk,
    )
    from pace.parallel import map_jobs
    from pace.runs import finish_run, start_run

    modes = [Mode("before", before or LIDAR_WALKER)]
    if after:
        modes.append(Mode("after", after))
    if reflex:
        modes += [Mode(f"{m.name} + reflex", m.policy, True) for m in list(modes)]
    pick = set(split_list(only))
    cs = [c for c in cases() if not pick or c.name in pick or c.group in pick]
    config = dict(robot="go1_hl_cool", load_kg=load_kg, modes=[vars(m) for m in modes],
                  cases=[c.name for c in cs], seeds=seeds, seconds=seconds)  # fmt: skip
    run = start_run("ground", config, seeds=range(seeds))
    jobs = [(c, m, load_kg, s, seconds) for c in cs for m in modes for s in range(seeds)]
    rows = map_jobs(walk, jobs, workers=workers)
    flat = [k for k in rows[0] if not isinstance(rows[0][k], dict)]
    with open(run / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, flat + ["slip_speed_on", "time_on"])
        w.writeheader()
        w.writerows({**r, "slip_speed_on": json.dumps(r["slip_speed_on"]),
                     "time_on": json.dumps(r["time_on"])} for r in rows)  # fmt: skip
    summary = summarize(rows)
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        keep = s["speed_retention"]
        typer.echo(f"{s['case']:<30} {s['mode']:<16} fell {100 * s['fall_rate']:5.1f} %  "
                   f"speed {s['speed_mps']:.2f} m/s ({100 * (keep or 0):3.0f} %)  "
                   f"slip {s['slip_ratio']:.2f}  sink {s['sink_mean_cm']:.1f} cm  "
                   f"CoT {s['cot']:.2f}")  # fmt: skip
    fig = run / "ground.png"
    note = f"{STATUS} | {seeds} walks of {seconds:g} s per bar, {load_kg:g} kg, 0.8 m/s command"
    plot_summary(summary, fig, f"Ground chaos: heavy carrier with {load_kg:g} kg", note)
    head = run / "ground_headline.png"
    plot_headline(summary, head, f"Ground chaos, {load_kg:g} kg: what adapts", note)
    plot_models(run / "ground_models.png")
    finish_run(run, {"results": run / "results.csv", "summary": run / "summary.json",
                     "figure": fig, "headline": head,
                     "models": run / "ground_models.png"})  # fmt: skip
    typer.echo(f"run folder: {run} (simulation only)")
