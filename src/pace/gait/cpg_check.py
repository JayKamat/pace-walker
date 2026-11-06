"""Gait check: how well does ARC-RL's hand-made trot (CPG controller) walk the Leaper?

Runs every preset x payload x seed on flat ground, records one row per episode, and writes
``results.csv`` and ``summary.md`` (optionally MP4s and a per-step log) into a run folder
made by ``pace.runs``.

Energy and cost of transport (CoT) are in *relative* units. The Leaper model is not
physically scaled (0.22 kg body, 150 N·m motors, heavy joint armature), so absolute
CoT from it is unreliable. Use them only to compare runs with each other.
"""

from __future__ import annotations

import csv
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from pace.parallel import map_jobs
from pace.registry import ROBOTS, WALKERS
from pace.sim.episode import run_episode as run_episode_loop
from pace.sim.steplog import StepLogger

PRESETS = ("slow", "medium", "fast")
PAYLOADS = (0.0, 0.2, 0.4)
SEEDS = (0, 1, 2, 3, 4)
STEPS = 1000  # control steps; 1000 x 0.05 s = 50 s
VIDEO_PAYLOADS = (0.0, 0.4)
G = 9.81


@dataclass
class GaitRow:
    preset: str
    payload_frac: float
    payload_kg: float
    total_mass_kg: float
    seed: int
    fell: bool
    steps: int
    distance_m: float
    mean_speed_mps: float
    lateral_drift_m: float
    energy_rel: float
    cot_rel: float
    episode_return: float


def _use_gl_for_video() -> None:
    """Pick an OpenGL backend that can render offscreen. Must run before MuJoCo is imported."""
    if "mujoco" in sys.modules and os.environ.get("MUJOCO_GL") == "disable":
        raise RuntimeError(
            "MuJoCo was already imported with rendering disabled; run video in a fresh process."
        )
    os.environ["MUJOCO_GL"] = "glfw" if sys.platform == "darwin" else "egl"


def _render_following_torso(env):
    """Render one frame with the camera centred on the torso.

    Gymnasium resets the camera to free mode on every render, so a tracking camera is
    ignored; instead we move the free camera's look-at point each frame.
    """
    renderer = env.unwrapped.mujoco_renderer
    if renderer.viewer is None:
        env.render()  # creates the viewer
    renderer.viewer.cam.lookat[:] = env.unwrapped.data.body(1).xpos
    return env.render()


def run_episode(
    preset: str,
    payload_frac: float,
    seed: int,
    steps: int = STEPS,
    frames: list | None = None,
    step_log: list | None = None,
    robot: str = "leaper",
    walker: str = "cpg",
) -> GaitRow:
    """Walk one episode with a registered robot and walker (``preset`` is the walker setting).

    If ``frames`` is a list, rendered RGB frames are appended to it. If ``step_log`` is a
    list, one dict per control step is appended to it (see docs/engineering/DATA_DICTIONARY.md).
    """
    kwargs = {}
    if frames is not None:
        kwargs = dict(
            render_mode="rgb_array",
            width=640,
            height=480,
            default_camera_config={"distance": 2.0, "elevation": -20.0, "azimuth": 120.0},
        )
    env, info = ROBOTS.get(robot)(payload_frac, **kwargs)
    try:
        w = WALKERS.get(walker)(env, preset)
        before = after = None
        if frames is not None:

            def before():
                frames.append(_render_following_torso(env))

        if step_log is not None:
            logger = StepLogger(env, preset=preset, payload_frac=payload_frac, seed=seed)

            def after(n, action, reward, terminated, info_):
                step_log.append(logger.row(n, action, reward, terminated, info_))

        res = run_episode_loop(env, w, seed, steps, before_step=before, after_step=after)
    finally:
        env.close()
    dist = res.distance_m
    mass = info.total_mass_kg + info.payload_kg
    return GaitRow(
        preset=preset,
        payload_frac=payload_frac,
        payload_kg=round(info.payload_kg, 4),
        total_mass_kg=round(mass, 4),
        seed=seed,
        fell=res.fell,
        steps=res.steps,
        distance_m=dist,
        mean_speed_mps=dist / res.t_end_s,
        lateral_drift_m=abs(res.y_end - res.y0),
        energy_rel=res.energy_cmd,
        cot_rel=res.energy_cmd / (mass * G * max(dist, 1e-6)),
        episode_return=res.episode_return,
    )


def _episode_job(job: tuple) -> tuple[GaitRow, list | None]:
    """Module-level so worker processes can run it. Returns (row, step log or None)."""
    preset, frac, seed, steps, log_steps, robot, walker = job
    log = [] if log_steps else None
    row = run_episode(preset, frac, seed, steps, step_log=log, robot=robot, walker=walker)
    return row, log


def run_grid(
    presets=PRESETS,
    payloads=PAYLOADS,
    seeds=SEEDS,
    steps: int = STEPS,
    step_log: list | None = None,
    workers: int = 1,
    robot: str = "leaper",
    walker: str = "cpg",
) -> list[GaitRow]:
    """Every preset x payload x seed, in that order, over ``workers`` processes. Results are
    identical to a serial run; if ``step_log`` is a list, every episode's steps are appended."""
    jobs = [
        (p, float(f), int(s), steps, step_log is not None, robot, walker)
        for p in presets
        for f in payloads
        for s in seeds
    ]
    rows = []
    for row, log in map_jobs(_episode_job, jobs, workers):
        rows.append(row)
        if step_log is not None:
            step_log.extend(log)
    return rows


def write_step_log(step_log: list[dict], out_dir: Path) -> Path:
    """One row per control step for every episode, as Parquet."""
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "steps.parquet"
    pd.DataFrame(step_log).to_parquet(path, index=False)
    return path


def summarize(rows: list[GaitRow]) -> str:
    """Markdown table: mean ± std over seeds for each preset x payload."""
    cols = [
        ("distance_m", "distance (m)", 2),
        ("mean_speed_mps", "speed (m/s)", 3),
        ("lateral_drift_m", "drift (m)", 2),
        ("energy_rel", "energy (rel)", 1),
        ("cot_rel", "CoT (rel)", 1),
        ("episode_return", "return", 0),
    ]
    head = "| preset | payload | payload kg | falls | " + " | ".join(c[1] for c in cols) + " |"
    lines = [head, "|" + "---|" * (4 + len(cols))]
    groups: dict[tuple[str, float], list[GaitRow]] = {}
    for r in rows:
        groups.setdefault((r.preset, r.payload_frac), []).append(r)
    for (preset, frac), rs in groups.items():
        cells = []
        for key, _, d in cols:
            v = np.array([getattr(r, key) for r in rs])
            cells.append(f"{v.mean():.{d}f} ± {v.std():.{d}f}")
        falls = f"{sum(r.fell for r in rs)}/{len(rs)}"
        lines.append(
            f"| {preset} | {frac:g} | {rs[0].payload_kg:.3f} | {falls} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines)


def write_outputs(rows: list[GaitRow], out_dir: Path, steps: int) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0])))
        w.writeheader()
        w.writerows(asdict(r) for r in rows)
    table = summarize(rows)
    (out_dir / "summary.md").write_text(
        "# Gait check: ARC-RL CPG trot on the Leaper (simulation only)\n\n"
        f"Flat ground, up to {steps} control steps (0.05 s each). Mean ± std over seeds.\n"
        "Energy and CoT are relative units (model is not physically scaled).\n\n" + table + "\n"
    )
    return table


def record_videos(
    presets, out_dir: Path, steps: int = STEPS, payloads=VIDEO_PAYLOADS
) -> list[Path]:
    import imageio

    paths = []
    for preset in presets:
        for frac in payloads:
            frames: list = []
            run_episode(preset, frac, seed=0, steps=steps, frames=frames)
            path = out_dir / f"{preset}_payload{frac:g}.mp4"
            imageio.mimsave(path, frames, fps=20)
            paths.append(path)
    return paths
