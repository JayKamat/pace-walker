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
def demo(
    name: str = typer.Argument("", help="Demo name; leave empty for the menu."),
    seed: int = typer.Option(0, help="Added to each run's study seed."),
    speed: int = typer.Option(0, help="Times real time: 1, 2, 5, 10, 20 or 40 (0: default)."),
    check: bool = typer.Option(False, help="Only check that every demo's files are here."),
    headless: bool = typer.Option(False, help="Walk the runs with no window and print results."),
    snapshot: str = typer.Option("", help="Save one frame to this PNG, then close the window."),
    snapshot_at: float = typer.Option(30.0, help="--snapshot: simulated seconds to play first."),
):
    """Play the progress deck's job A videos live in a MuJoCo window (simulation only)."""
    from pace.demo import DEMOS, SPEEDS, menu, missing_files, play_demo, run_headless

    if check:
        gone = {n: missing_files(d) for n, d in DEMOS.items()}
        for n, files in gone.items():
            typer.echo(f"{n}: " + ("ready" if not files else f"MISSING {files}"))
        raise typer.Exit(code=1 if any(gone.values()) else 0)
    if not name:
        menu()
        return
    if name not in DEMOS:
        raise typer.BadParameter(f"unknown demo {name!r}; choose from {', '.join(DEMOS)}")
    if speed and speed not in SPEEDS:
        raise typer.BadParameter(f"--speed must be one of {SPEEDS}")
    if headless:
        run_headless(DEMOS[name], seed)
        return
    play_demo(name, seed, speed, snapshot=snapshot, snapshot_at_s=snapshot_at)


@app.command()
def play(
    preset: str = typer.Option("medium", help="CPG preset: slow, medium or fast."),
    payload: float = typer.Option(0.0, help="Extra torso mass as a fraction of body mass."),
    seed: int = typer.Option(0, help="Reset seed."),
    robot: str = typer.Option("leaper", help="Registered robot: leaper or leaper_phys."),
    walker: str = typer.Option("cpg", help="Registered walker (play supports cpg)."),
    terrain: str = typer.Option("flat", help="Ground: flat, or quincy (real lidar patch)."),
    patch: str = typer.Option("300,200", help="quincy: patch corner row,col (m, from NW)."),
    size: float = typer.Option(30.0, help="quincy: patch width in real meters."),
    terrain_scale: float = typer.Option(1.0, help="quincy: shrink the ground by this factor."),
    job: str = typer.Option("", help="quincy: walk a job from configs/sites.yaml, e.g. A."),
    route: str = typer.Option("least_cost", help="--job: least_cost or shortest route."),
    balance: bool = typer.Option(False, help="Start with the balance reflex on (key 5)."),
    terrain_gait: bool = typer.Option(False, help="Switch trot settings by the slope ahead."),
):
    """Open a MuJoCo window and drive the robot live (keys are printed at start)."""
    import os
    import sys
    from pathlib import Path

    if robot not in ("leaper", "leaper_phys") or walker != "cpg":
        raise typer.BadParameter("play supports --robot leaper|leaper_phys --walker cpg only")
    if terrain not in ("flat", "quincy"):
        raise typer.BadParameter("--terrain must be flat or quincy")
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
        args += ["--robot", robot, "--terrain", terrain, "--patch", patch]
        args += ["--size", str(size), "--terrain-scale", str(terrain_scale)]
        args += ["--job", job, "--route", route]
        args += ["--balance"] if balance else []
        args += ["--terrain-gait"] if terrain_gait else []
        os.execv(str(mjpython), [str(mjpython), "-m", "pace", "play", *args])

    os.environ["MUJOCO_GL"] = "glfw"  # the viewer needs a real window
    from pace.play import STALL_S, quincy_job, quincy_patch
    from pace.play import play as run_play

    tile = path = None
    if job:
        if route not in ("least_cost", "shortest"):
            raise typer.BadParameter("--route must be least_cost or shortest")
        tile, path, info = quincy_job(job, route)
        typer.echo(
            f"Quincy job {job}, {route} route: {info['length_m']:.0f} m, P(fall) "
            f"{info['p_fall']:.2f} (ILLUSTRATIVE slope curve; simulation). The robot steers "
            f"itself; after a fall or a {STALL_S:g} s stall it is stood up 1 m further on."
        )
    elif terrain == "quincy":
        row, col = (int(v) for v in patch.split(","))
        tile = quincy_patch(row, col, size, terrain_scale)
        typer.echo(f"Quincy Quarries lidar patch {tile.tile_id} (USGS 3DEP 1 m, simulation)")
    run_play(preset, payload, seed, robot, tile, path, balance, terrain_gait)
