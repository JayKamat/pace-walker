"""Gait check: how well does ARC-RL's hand-made trot (CPG controller) walk the Leaper?

Runs every preset x payload x seed on flat ground, records one row per episode, and writes
``results.csv`` and ``summary.md`` (optionally MP4s) to ``runs/gait_check_<timestamp>/``.

Energy and cost of transport (CoT) are in *relative* units. The Leaper model is not
physically scaled (0.22 kg body, 150 N·m motors, heavy joint armature), so absolute
CoT from it is unreliable. Use them only to compare runs with each other.
"""

from __future__ import annotations

import csv
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from pace.paths import REPO_ROOT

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


def _controller_class():
    from pace.sim.arcrl import register_envs

    register_envs()
    from src.controllers.cpg_controller_leaper import ScriptedCPGControllerLeaper

    return ScriptedCPGControllerLeaper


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


FEET = ("fl_foot", "fr_foot", "rl_foot", "rr_foot")


def _quat_to_rpy(q) -> tuple[float, float, float]:
    """MuJoCo quaternion (w, x, y, z) -> roll, pitch, yaw in radians (ZYX convention)."""
    w, x, y, z = (float(v) for v in q)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


class _StepLogger:
    """Builds one flat dict per control step: torso state, env info, actions, joints, contacts."""

    def __init__(self, env, preset: str, payload_frac: float, seed: int):
        import mujoco

        self._mj = mujoco
        self.u = env.unwrapped
        m = self.u.model
        self.meta = {"preset": preset, "payload_frac": payload_frac, "seed": seed}
        # joint names in actuator order, e.g. "fl_hip"
        self.joints = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[i, 0]))
            for i in range(m.nu)
        ]
        self.foot_ids = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f): f.split("_")[0] for f in FEET
        }
        self._f6 = np.zeros(6)

    def _contacts(self) -> dict:
        m, d = self.u.model, self.u.data
        force = dict.fromkeys(self.foot_ids.values(), 0.0)
        other = 0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if 0 not in (b1, b2):  # only robot-ground contacts
                continue
            body = b2 if b1 == 0 else b1
            if body in self.foot_ids:
                self._mj.mj_contactForce(m, d, i, self._f6)
                force[self.foot_ids[body]] += abs(float(self._f6[0]))
            else:
                other += 1
        row = {}
        for leg, f in force.items():
            row[f"{leg}_contact_force"] = f
            row[f"{leg}_in_contact"] = f > 0.0
        for fid, leg in self.foot_ids.items():
            row[f"{leg}_foot_z"] = float(d.xpos[fid][2])
        row["non_foot_ground_contacts"] = other
        return row

    def row(self, step: int, action, reward, terminated, info: dict) -> dict:
        d = self.u.data
        roll, pitch, yaw = _quat_to_rpy(d.qpos[3:7])
        r = {"step": step, "t": step * float(self.u.dt), **self.meta}
        r.update(
            torso_x=float(d.qpos[0]),
            torso_y=float(d.qpos[1]),
            torso_z=float(d.qpos[2]),
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            vel_x=float(d.qvel[0]),
            vel_y=float(d.qvel[1]),
            vel_z=float(d.qvel[2]),
            ang_vel_x=float(d.qvel[3]),
            ang_vel_y=float(d.qvel[4]),
            ang_vel_z=float(d.qvel[5]),
            reward=float(reward),
            terminated=bool(terminated),
        )
        r.update({f"info_{k}": float(v) for k, v in info.items()})
        for i, j in enumerate(self.joints):
            r[f"action_{j}"] = float(action[i])
            r[f"q_{j}"] = float(d.qpos[7 + i])
            r[f"qd_{j}"] = float(d.qvel[6 + i])
            r[f"force_{j}"] = float(d.actuator_force[i])
        r.update(self._contacts())
        return r


def run_episode(
    preset: str,
    payload_frac: float,
    seed: int,
    steps: int = STEPS,
    frames: list | None = None,
    step_log: list | None = None,
) -> GaitRow:
    """Walk one episode.

    If ``frames`` is a list, rendered RGB frames are appended to it. If ``step_log`` is a
    list, one dict per control step is appended to it (see docs/DATA_DICTIONARY.md).
    """
    from pace.sim.leaper import make_env

    ctrl_cls = _controller_class()
    kwargs = {}
    if frames is not None:
        kwargs = dict(
            render_mode="rgb_array",
            width=640,
            height=480,
            default_camera_config={"distance": 2.0, "elevation": -20.0, "azimuth": 120.0},
        )
    env, info = make_env(payload_frac, **kwargs)
    try:
        ctrl = ctrl_cls(env, preset=preset)
        env.reset(seed=seed)
        ctrl.reset()
        u = env.unwrapped
        data, dt = u.data, float(u.dt)
        x0, y0 = float(data.qpos[0]), float(data.qpos[1])
        logger = _StepLogger(env, preset, payload_frac, seed) if step_log is not None else None
        energy, ret, fell, n = 0.0, 0.0, False, 0
        for _ in range(steps):
            if frames is not None:
                frames.append(_render_following_torso(env))
            action = ctrl.act()
            _, reward, terminated, truncated, step_info = env.step(action)
            ctrl.step_phase()
            n += 1
            if logger is not None:
                step_log.append(logger.row(n, action, reward, terminated, step_info))
            ret += float(reward)
            energy += float(np.sum(np.abs(data.actuator_force * data.qvel[6:18]))) * dt
            if terminated:
                fell = True
                break
            if truncated:
                break
        dist = float(data.qpos[0]) - x0
        mass = info.total_mass_kg + info.payload_kg
        return GaitRow(
            preset=preset,
            payload_frac=payload_frac,
            payload_kg=round(info.payload_kg, 4),
            total_mass_kg=round(mass, 4),
            seed=seed,
            fell=fell,
            steps=n,
            distance_m=dist,
            mean_speed_mps=dist / (n * dt),
            lateral_drift_m=abs(float(data.qpos[1]) - y0),
            energy_rel=energy,
            cot_rel=energy / (mass * G * max(dist, 1e-6)),
            episode_return=ret,
        )
    finally:
        env.close()


def run_grid(
    presets=PRESETS, payloads=PAYLOADS, seeds=SEEDS, steps: int = STEPS, step_log=None
) -> list[GaitRow]:
    return [
        run_episode(p, f, s, steps, step_log=step_log)
        for p in presets
        for f in payloads
        for s in seeds
    ]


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


def new_run_dir() -> Path:
    return REPO_ROOT / "runs" / f"gait_check_{datetime.now():%Y%m%d_%H%M%S}"
