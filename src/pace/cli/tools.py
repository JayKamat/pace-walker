"""version, doctor, play, run."""

from __future__ import annotations

import os
import sys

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
    cinematic: bool = typer.Option(
        False, help="Sky, sun and shadows, with balance markers (key B toggles them)."
    ),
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
    play_demo(name, seed, speed, snapshot=snapshot, snapshot_at_s=snapshot_at, cinematic=cinematic)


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


@app.command()
def film(
    name: str = typer.Argument("carrier", help="Demo to film (see `pace demo`)."),
    seconds: float = typer.Option(30.0, help="Video length in seconds."),
    skip: float = typer.Option(10.0, help="Simulated seconds walked before filming."),
    speed: float = typer.Option(1.0, help="Simulated seconds per video second."),
    width: int = typer.Option(1280, help="Video width in pixels (height is 9/16 of it)."),
    orbit: float = typer.Option(0.0, help="Camera orbit speed, degrees per second."),
    push: float = typer.Option(0.0, help="Shove the robot every 3 s by this many m/s."),
    out: str = typer.Option("", help="Output .mp4 (default data/interim/films/<name>.mp4)."),
):
    """Render a demo run as a presentation video: sky, shadows, balance markers, HUD."""
    from pathlib import Path

    if sys.platform != "darwin":
        os.environ.setdefault("MUJOCO_GL", "egl")
    from pace.film import Shot, film_demo

    shot = Shot(width=width, height=width * 9 // 16, seconds=seconds, speed=speed,
                skip_s=skip, orbit_deg_per_s=orbit, push_mps=push)  # fmt: skip
    path = film_demo(name, shot, Path(out) if out else None, echo=typer.echo)
    typer.echo(f"wrote {path} (simulation only)")


@app.command()
def stress(
    load_kg: float = typer.Option(90.0, help="Payload on the heavy carrier, kg."),
    policy: str = typer.Option("", help="Walker .pt (default: the lidar walker)."),
    rated: float = typer.Option(174.0, help="Continuous motor torque, N·m (145 = today's)."),
    seeds: int = typer.Option(20, help="Walks per stress level."),
    seconds: float = typer.Option(20.0, help="Length of each walk, s."),
    workers: int = typer.Option(4, help="Parallel workers."),
):
    """Balance stress test: shoves, noise, lag, weak motors, slippery ground, shifted load."""
    import csv
    import json
    from pathlib import Path

    os.environ.setdefault("MUJOCO_GL", "disable")
    from pace.demo import CARRIER_KG, LIDAR_WALKER
    from pace.parallel import map_jobs
    from pace.registry import GO1_HL_SCALE
    from pace.runs import finish_run, start_run
    from pace.sim.stress import stress_jobs, stress_ladder, summarize

    policy = policy or LIDAR_WALKER
    kwargs = dict(load_frac=load_kg / CARRIER_KG, payload_layout="panniers",
                  motor_rated_nm=rated, height_scan=True)  # fmt: skip
    ladder = stress_ladder(GO1_HL_SCALE)
    config = dict(robot="go1_hl", load_kg=load_kg, policy=policy, rated_nm=rated,
                  seeds=seeds, seconds=seconds, speed_mps=0.8,
                  stresses=[s.name for s in ladder])  # fmt: skip
    run = start_run("stress", config, seeds=range(seeds))
    jobs = stress_jobs("go1_hl", kwargs, policy, ladder, range(seeds), seconds, 0.8)
    rows = map_jobs(_stress_job, jobs, workers=workers)
    keys = sorted({k for r in rows for k in r})
    with open(run / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        typer.echo(
            f"{s['stress']:<20} falls {s['falls']:>2}/{s['walks']}   "
            f"margin p05 {s['margin_p05_cm']:+5.1f} cm   mean {s['margin_mean_cm']:+5.1f} cm"
        )
    from pace.sim.stress import plot_summary

    fig = run / "stress.png"
    plot_summary(
        summary, fig, f"Where balance breaks: heavy carrier, {load_kg:g} kg, {Path(policy).stem}"
    )
    finish_run(
        run, {"results": run / "results.csv", "summary": run / "summary.json", "figure": fig}
    )
    typer.echo(f"run folder: {run} (simulation only)")


def _stress_job(job):
    from pace.sim.stress import walk_stressed

    return walk_stressed(job)


@app.command()
def compare(
    walker: list[str] = typer.Option(
        ...,
        help="LABEL=POLICY.pt[=STRESS_SUMMARY.json], once per panel, left to right.",
    ),
    load_kg: float = typer.Option(90.0, help="Payload on the heavy carrier, kg."),
    seed: int = typer.Option(0, help="Seed for every panel."),
    width: int = typer.Option(1920, help="Video width in pixels."),
    workers: int = typer.Option(4, help="Scenes rendered in parallel."),
):
    """Side-by-side video of walkers under the same stresses, plus a fall-rate chart."""
    if sys.platform != "darwin":
        os.environ.setdefault("MUJOCO_GL", "egl")
    from pace.compare import Walker
    from pace.compare import compare as run_compare

    walkers = []
    for spec in walker:
        parts = spec.split("=")
        if len(parts) not in (2, 3):
            raise typer.BadParameter(f"--walker {spec!r}: use LABEL=POLICY[=SUMMARY]")
        walkers.append(Walker(*parts))
    out = run_compare(walkers, load_kg=load_kg, seed=seed, width=width, workers=workers,
                      echo=typer.echo)  # fmt: skip
    typer.echo(f"wrote {out} (simulation only)")
