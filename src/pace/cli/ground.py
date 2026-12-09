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
    adapt: str = typer.Option(
        "",
        help="Ground adaptation module (.pt, pace ground-adapt): also "
        "run the first walker with the estimate-driven reflex.",
    ),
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
    if adapt:
        from pace.ground import ADAPT_REFLEX

        modes.append(Mode("before + estimate reflex", modes[0].policy, True, ADAPT_REFLEX, adapt))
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


@app.command("ground-adapt")
def ground_adapt(
    policy: str = typer.Option("", help="Walker driving the data walks (.pt); default lidar."),
    walks: int = typer.Option(400, help="Training walks (random ground layouts and ramps)."),
    test: int = typer.Option(24, help="Held-out walks for the scores."),
    seconds: float = typer.Option(20.0, help="Length of each walk, s."),
    epochs: int = typer.Option(10, help="Passes over the training windows."),
    workers: int = typer.Option(4, help="Parallel workers."),
):
    """Trains the ground adaptation module (pace.train.adapt): estimates the grip and sinkage
    under each foot from the last second of the robot's own sensing. Writes adapt.pt and
    scores.json into a run folder; use it with ``pace ground --adapt``."""
    import json

    os.environ.setdefault("MUJOCO_GL", "disable")
    from pace.ground import LIDAR_WALKER
    from pace.parallel import map_jobs
    from pace.runs import finish_run, start_run
    from pace.train import adapt

    policy = policy or LIDAR_WALKER
    config = dict(policy=policy, walks=walks, test=test, seconds=seconds, epochs=epochs)
    run = start_run("ground_adapt", config, seeds=range(walks))
    rng = __import__("numpy").random.default_rng(0)
    jobs = [(policy, 1000 + i, "", bool(i % 2), seconds, float(rng.uniform(60, 120)))
            for i in range(walks)]  # fmt: skip
    jobs += [(policy, 9000 + i, "", bool(i % 2), seconds, 110.0) for i in range(test)]
    data = map_jobs(adapt.collect, jobs, workers=workers)
    d = adapt.fit(data[:walks], data[walks:], epochs=epochs, echo=typer.echo)
    adapt.save(d, run / "adapt.pt")
    (run / "scores.json").write_text(json.dumps(d["scores"], indent=2))
    finish_run(run, {"module": run / "adapt.pt", "scores": run / "scores.json"})
    typer.echo(f"run folder: {run} (simulation only)")
