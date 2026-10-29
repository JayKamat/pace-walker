"""Command-line entry point: `uv run pace --help`."""

from __future__ import annotations

import typer

from pace import __version__

app = typer.Typer(help="PACE pipeline commands.", no_args_is_help=True)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def doctor(walk: bool = typer.Option(True, help="Also step the Leaper for 20 control steps.")):
    """Check this machine's setup (Python, packages, ARC-RL, MuJoCo)."""
    from pace import doctor as d

    n = d.run(walk=walk)
    typer.echo("All good." if n == 0 else f"{n} problem(s) found.")
    raise typer.Exit(code=1 if n else 0)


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
):
    """Measure ARC-RL's hand-made trot on flat ground across presets and payloads."""
    from pace.gait import cpg_check

    if video:
        cpg_check._use_gl_for_video()
    preset_list = [p.strip() for p in presets.split(",") if p.strip()]
    payload_list = [float(p) for p in payloads.split(",") if p.strip()]
    out = cpg_check.new_run_dir()
    step_log: list | None = [] if log_steps else None
    rows = cpg_check.run_grid(preset_list, payload_list, range(seeds), steps, step_log=step_log)
    typer.echo(cpg_check.write_outputs(rows, out, steps))
    if step_log is not None:
        typer.echo(f"step log: {cpg_check.write_step_log(step_log, out)} ({len(step_log)} rows)")
    if video:
        for p in cpg_check.record_videos(preset_list, out, steps):
            typer.echo(f"video: {p}")
    typer.echo(f"Results in {out}")


# Pipeline stages get their own commands as they are built, e.g.
#   pace terrain fetch --site quincy     (Henry)
#   pace sim walk --payload 0.2          (Jay)
#   pace eval run --site <held-out>      (both)

if __name__ == "__main__":
    app()
