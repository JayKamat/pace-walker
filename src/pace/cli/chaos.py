"""chaos: obstacles that appear on and cross the route (pace.chaos, pace.sim.chaos)."""

from __future__ import annotations

import os

import typer

from pace.cli.app import app, split_list


@app.command()
def chaos(
    load_kg: float = typer.Option(110.0, help="Payload on the heavy carrier, kg."),
    densities: str = typer.Option("0,0.5,1,2,4", help="Chaos events per 10 m of route."),
    modes: str = typer.Option("blind,static,predict,pace", help="Which walkers to compare."),
    seeds: int = typer.Option(10, help="Trips per mode and density."),
    trip_m: float = typer.Option(120.0, help="Length of job A's route to walk, m."),
    workers: int = typer.Option(4, help="Parallel workers."),
):
    """Chaos trials: avoided, hit and fall rates per chaos density, for each mode."""
    import csv
    import json

    os.environ.setdefault("MUJOCO_GL", "disable")
    from pace.chaos import STATUS, ChaosSetup, plot_summary, summarize
    from pace.parallel import map_jobs
    from pace.runs import finish_run, start_run

    dens, mode_list = split_list(densities, float), split_list(modes)
    config = dict(robot="go1_hl", load_kg=load_kg, densities=dens, modes=mode_list,
                  seeds=seeds, trip_m=trip_m, route="job A least_cost")  # fmt: skip
    run = start_run("chaos", config, seeds=range(800, 800 + seeds))
    jobs = [(ChaosSetup(m, d, load_kg, 800 + s, trip_m), 3 * trip_m / 0.8 + 60)
            for m in mode_list for d in dens for s in range(seeds)]  # fmt: skip
    rows = map_jobs(_trip, jobs, workers=workers)
    keys = [k for k in rows[0] if k != "hits_by_kind"] + ["hits_by_kind"]
    with open(run / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({**r, "hits_by_kind": json.dumps(r["hits_by_kind"])} for r in rows)
    summary = summarize(rows)
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        hit = 100 * (1 - s["avoid_rate"]) if s["events"] else 0.0
        typer.echo(
            f"{s['mode']:<8} {s['per_10m']:>4g}/10 m  obstacles {s['events']:>4}  hit {hit:5.1f} %"
            f"  falls/trip {s['falls_per_trip']:.2f}  finished {s['finished']}/{s['trips']}"
        )
    fig = run / "chaos.png"
    note = f"{STATUS} | {seeds} trips of {trip_m:g} m per point, job A least-cost route"
    plot_summary(summary, fig, f"Chaos on the route: heavy carrier, {load_kg:g} kg", note)
    finish_run(run, {"results": run / "results.csv", "summary": run / "summary.json",
                     "figure": fig})  # fmt: skip
    typer.echo(f"run folder: {run} (simulation only)")


def _trip(job):
    from pace.chaos import trip

    return trip(job)
