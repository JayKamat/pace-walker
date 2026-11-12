"""walk-log (flat floor) and walk-terrain (made-up height tiles)."""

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


@app.command("walk-terrain")
def walk_terrain(
    slopes: str = typer.Option("0,2,4,6", help="Comma-separated slopes in degrees."),
    roughness: str = typer.Option("0,0.005,0.01", help="Comma-separated RMS bump heights (m)."),
    step_heights: str = typer.Option("0", help="Comma-separated step heights (m)."),
    headings: str = typer.Option(
        "0,45,90,135,180,225,270,315", help="Comma-separated headings (0 = straight uphill)."
    ),
    loads: str = typer.Option("0,0.2,0.4", help="Comma-separated load fractions (0-0.4)."),
    presets: str = typer.Option("medium", help="Comma-separated walker settings."),
    seeds: int = typer.Option(5, help="Seeds per setting (0..N-1)."),
    steps: int = typer.Option(400, help="Max control steps per walk (0.05 s each)."),
    workers: int = typer.Option(1, help="Parallel processes (results identical to 1)."),
    robot: str = typer.Option("leaper_phys", help="Registered robot."),
    walker: str = typer.Option("cpg", help="Registered walker."),
    out: str = typer.Option("", help="Walk table folder (default data/processed/walks)."),
):
    """Log walks on made-up terrain tiles at 8 headings into the walk table (site=synth)."""
    from pace.config import TerrainWalkConfig, from_dict
    from pace.experiments import run_terrain_walks

    cfg = from_dict(
        TerrainWalkConfig,
        dict(slopes=split_list(slopes, float), roughness=split_list(roughness, float),
             step_heights=split_list(step_heights, float), headings=split_list(headings, int),
             loads=split_list(loads, float), presets=split_list(presets), seeds=seeds,
             steps=steps, workers=workers, robot=robot, walker=walker, out=out),
    )  # fmt: skip
    run_terrain_walks(cfg, echo=typer.echo)
