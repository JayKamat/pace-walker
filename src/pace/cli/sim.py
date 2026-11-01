"""walk-log (later: walks on terrain tiles)."""

from __future__ import annotations

import typer

from pace.cli.app import app, split_list


@app.command("walk-log")
def walk_log(
    presets: str = typer.Option("slow,medium,fast", help="Comma-separated walker settings."),
    loads: str = typer.Option("0,0.2,0.4", help="Comma-separated load fractions (0-0.4)."),
    seeds: int = typer.Option(5, help="Seeds per setting (0..N-1)."),
    steps: int = typer.Option(1000, help="Max control steps per walk (0.05 s each)."),
    workers: int = typer.Option(1, help="Parallel processes (results identical to 1)."),
    robot: str = typer.Option("leaper", help="Registered robot."),
    walker: str = typer.Option("cpg", help="Registered walker."),
    out: str = typer.Option("", help="Walk table folder (default data/processed/walks)."),
):
    """Log walks on flat ground as WalkRecord rows (deck slide 13) into the walk table."""
    from pace.config import WalkLogConfig, from_dict
    from pace.experiments import run_walk_log

    cfg = from_dict(
        WalkLogConfig,
        dict(presets=split_list(presets), loads=split_list(loads, float), seeds=seeds,
             steps=steps, workers=workers, robot=robot, walker=walker, out=out),
    )  # fmt: skip
    run_walk_log(cfg, echo=typer.echo)
