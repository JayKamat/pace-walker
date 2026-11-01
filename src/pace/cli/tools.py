"""version, doctor, play, run."""

from __future__ import annotations

import typer

from pace.cli.app import app


@app.command()
def version() -> None:
    """Print the package version."""
    from pace import __version__

    typer.echo(__version__)


@app.command()
def doctor(walk: bool = typer.Option(True, help="Also step the Leaper for 20 control steps.")):
    """Check this machine's setup (Python, packages, ARC-RL, MuJoCo)."""
    from pace import doctor as d

    n = d.run(walk=walk)
    typer.echo("All good." if n == 0 else f"{n} problem(s) found.")
    raise typer.Exit(code=1 if n else 0)


@app.command()
def run(
    experiment: str = typer.Argument(
        ..., help="Experiment YAML, e.g. configs/experiments/walk_log.yaml"
    ),
    overrides: list[str] = typer.Argument(
        None, help="key=value overrides, e.g. workers=4 seeds=10"
    ),
):
    """Run any experiment from a YAML file (see configs/experiments/)."""
    from pace.config import load_experiment
    from pace.experiments import RUNNERS

    name, cfg = load_experiment(experiment, overrides)
    RUNNERS[name](cfg, echo=typer.echo)


@app.command()
def play(
    preset: str = typer.Option("medium", help="CPG preset: slow, medium or fast."),
    payload: float = typer.Option(0.0, help="Extra torso mass as a fraction of body mass."),
    seed: int = typer.Option(0, help="Reset seed."),
    robot: str = typer.Option("leaper", help="Registered robot (play supports leaper)."),
    walker: str = typer.Option("cpg", help="Registered walker (play supports cpg)."),
):
    """Open a MuJoCo window and drive the robot live (keys are printed at start)."""
    import os
    import sys
    from pathlib import Path

    if (robot, walker) != ("leaper", "cpg"):
        raise typer.BadParameter("play currently supports --robot leaper --walker cpg only")
    # MuJoCo's passive viewer on macOS only works under `mjpython` (ships with the mujoco
    # wheel). Re-launch this same command under it once. Other OSes run it directly.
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
