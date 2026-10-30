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


@app.command("walk-log")
def walk_log(
    presets: str = typer.Option("slow,medium,fast", help="Comma-separated CPG presets."),
    loads: str = typer.Option("0,0.2,0.4", help="Comma-separated load fractions (0-0.4)."),
    seeds: int = typer.Option(5, help="Seeds per setting (0..N-1)."),
    steps: int = typer.Option(1000, help="Max control steps per walk (0.05 s each)."),
    out: str = typer.Option("", help="Output Parquet (default data/processed/walks.parquet)."),
):
    """Log stock-trot walks on flat ground as WalkRecord rows (deck slide 13) to Parquet."""
    from dataclasses import asdict
    from pathlib import Path

    import pandas as pd

    from pace.paths import PROCESSED
    from pace.sim.rollout import walk_grid

    preset_list = [p.strip() for p in presets.split(",") if p.strip()]
    load_list = [float(x) for x in loads.split(",") if x.strip()]
    records = walk_grid(preset_list, load_list, range(seeds), steps)
    df = pd.DataFrame([asdict(r) for r in records])
    path = Path(out) if out else PROCESSED / "walks.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    summary = df.groupby(["walker", "gait", "load_frac"], sort=False).agg(
        walks=("walk_id", "size"),
        falls=("fell", "sum"),
        speed_mps=("speed_mps", "mean"),
        cot=("cot", "mean"),
    )
    typer.echo(summary.round(3).to_string())
    typer.echo(f"{len(df)} walks -> {path}")


@app.command()
def play(
    preset: str = typer.Option("medium", help="CPG preset: slow, medium or fast."),
    payload: float = typer.Option(0.0, help="Extra torso mass as a fraction of body mass."),
    seed: int = typer.Option(0, help="Reset seed."),
):
    """Open a MuJoCo window and drive the stock Leaper live (keys are printed at start)."""
    import os
    import sys
    from pathlib import Path

    # MuJoCo's passive viewer on macOS only works under `mjpython` (ships with the mujoco
    # wheel). Re-launch this same command under it once.
    if sys.platform == "darwin" and not os.environ.get("PACE_UNDER_MJPYTHON"):
        mjpython = Path(sys.executable).parent / "mjpython"
        if not mjpython.exists():
            raise typer.BadParameter(
                f"mjpython not found at {mjpython}; run `uv sync --all-extras`."
            )
        os.environ["PACE_UNDER_MJPYTHON"] = "1"
        args = ["--preset", preset, "--payload", str(payload), "--seed", str(seed)]
        os.execv(str(mjpython), [str(mjpython), "-m", "pace", "play", *args])

    os.environ["MUJOCO_GL"] = "glfw"  # the viewer needs a real window
    from pace.play import play as run_play

    run_play(preset, payload, seed)


# Pipeline stages get their own commands as they are built, e.g.
#   pace terrain fetch --site quincy     (Henry)
#   pace sim walk --payload 0.2          (Jay)
#   pace eval run --site <held-out>      (both)

if __name__ == "__main__":
    app()
