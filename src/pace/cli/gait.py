"""gait-check (later: gait search)."""

from __future__ import annotations

import typer

from pace.cli.app import app, split_list


@app.command("gait-check")
def gait_check(
    presets: str = typer.Option("slow,medium,fast", help="Comma-separated CPG presets."),
    payloads: str = typer.Option("0,0.2,0.4", help="Comma-separated payload fractions."),
    seeds: int = typer.Option(5, help="Seeds per setting (0..N-1)."),
    steps: int = typer.Option(1000, help="Control steps per episode (0.05 s each)."),
    video: bool = typer.Option(False, help="Also save one MP4 per preset at payload 0 and 0.4."),
    log_steps: bool = typer.Option(
        False, help="Also write steps.parquet: one row per control step for every episode."
    ),
    workers: int = typer.Option(1, help="Parallel processes (results identical to 1)."),
    robot: str = typer.Option("leaper", help="Registered robot."),
    walker: str = typer.Option("cpg", help="Registered walker."),
):
    """Measure the stock trot on flat ground across presets and payloads."""
    from pace.config import GaitCheckConfig, from_dict
    from pace.experiments import run_gait_check

    cfg = from_dict(
        GaitCheckConfig,
        dict(presets=split_list(presets), payloads=split_list(payloads, float), seeds=seeds,
             steps=steps, video=video, log_steps=log_steps, workers=workers, robot=robot,
             walker=walker),
    )  # fmt: skip
    run_gait_check(cfg, echo=typer.echo)
