"""`pace doctor`: check that this machine can run every part of the pipeline."""

from __future__ import annotations

import importlib
import platform
import sys

CHECKS = [
    ("core", ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "pyarrow", "duckdb"]),
    ("sim", ["mujoco", "gymnasium", "torch", "cma"]),
    ("terrain", ["rasterio", "pyproj"]),
    ("dev", ["pytest", "ruff"]),
]


def _version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
    except Exception:
        return None
    return str(getattr(mod, "__version__", "ok"))


def run(walk: bool = True) -> int:
    """Print a report. Returns the number of problems found."""
    problems = 0
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    if sys.version_info[:2] != (3, 12):
        print("  !! expected Python 3.12 (run `uv sync` inside the repo)")
        problems += 1
    for group, mods in CHECKS:
        print(f"[{group}]")
        for m in mods:
            v = _version(m)
            print(f"  {'ok ' if v else 'MISSING'} {m} {v or ''}")
            problems += v is None
    from pace.sim import arcrl

    print("[ARC-RL]")
    print(f"  path {arcrl.arc_rl_path()}")
    if not arcrl.is_available():
        print("  MISSING: run `git submodule update --init` and `uv sync --all-extras`")
        return problems + 1
    if walk:
        from pace.sim.leaper import make_env

        env, info = make_env(payload_frac=0.2)
        env.reset(seed=0)
        for _ in range(20):
            env.step(env.action_space.sample())
        env.close()
        print(
            f"  ok Leaper: {info.act_dim} motors, obs {info.obs_dim}, body "
            f"{info.total_mass_kg:.2f} kg + payload {info.payload_kg:.3f} kg, "
            f"control step {info.control_dt:.3f} s"
        )
    return problems
