"""One logged walk: run a walker on a tile with a load and record the outcome.

Deck: slide 11 (module contract), slide 13 (walk table), slide 20 (what a walk records).
Every walk the project runs goes through ``walk``, so ``WalkRecord`` is the shared contract
with ``pace.data`` (Henry). Metric definitions live in ``configs/metrics.yaml``.

Today ``walk`` supports the stock ARC-RL CPG trot on flat ground (tile "flat", heading 0).
TODO (Jay): terrain tiles and headings (needs ``pace.terrain`` heightfields), SAC walkers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

G = 9.81
FLAT = "flat"
MAX_STEPS = 1000  # 50 s at 0.05 s per control step


@dataclass
class WalkRecord:
    """One row of ``walks.parquet`` (deck slide 13)."""

    walk_id: str  # unique: site, tile, seed, config hash
    site: str
    tile_id: str
    terrain_class: int | None  # k-means class of the tile; None until terrain classes exist
    heading_deg: float  # direction, 45° steps (0, 45, ..., 315)
    load_frac: float  # extra mass ÷ body mass, 0–0.4
    walker: str  # "cpg" or "sac"
    gait: str  # walker settings as JSON (CPG preset/params, or SAC checkpoint)
    seed: int
    fell: bool  # torso height left [0.2, 1.0] m
    t_end_s: float  # when the walk ended (fall or time limit)
    distance_m: float  # forward progress
    speed_mps: float  # distance_m / t_end_s
    energy_J: float  # Σ_t Σ_k |τ·ω|·Δt  (relative units for the stock Leaper)
    cot: float  # energy_J / (mass × 9.81 × distance_m)


def _parse_walker(walker: str) -> tuple[str, str]:
    """``"cpg:medium"`` -> ("cpg", "medium"). A bare preset name means the CPG trot."""
    kind, _, setting = walker.partition(":") if ":" in walker else ("cpg", "", walker)
    if kind != "cpg":
        raise NotImplementedError(f"walker {kind!r}: only the stock CPG trot exists so far")
    return kind, setting


def make_walk_id(site: str, tile_id: str, seed: int, config: dict) -> str:
    """site:tile:seed:<8-char hash of the config> (deck slide 13)."""
    h = hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    return f"{site}:{tile_id}:{seed}:{h}"


def walk(
    tile, heading, load_frac: float, walker, seed: int, max_steps: int = MAX_STEPS
) -> WalkRecord:
    """Walk ``walker`` across ``tile`` at ``heading`` carrying ``load_frac`` (deck slide 11).

    ``tile`` is ``"flat"`` for now; ``heading`` is in degrees (only 0 on flat ground);
    ``walker`` is ``"cpg:<preset>"`` with preset slow, medium or fast.
    Formulas from deck slide 20: E = sum |tau * omega| * dt, CoT = E / (M g d), v = d / t_end.
    """
    if tile != FLAT:
        raise NotImplementedError("terrain tiles come with pace.terrain heightfields")
    if heading != 0:
        raise NotImplementedError("on flat ground the stock trot only walks along +x (heading 0)")
    if not 0.0 <= load_frac <= 0.4:
        raise ValueError("load_frac must be within 0-0.4 (deck slide 19)")
    kind, preset = _parse_walker(walker)

    from pace.gait.cpg_check import _controller_class
    from pace.sim.leaper import make_env

    env, info = make_env(load_frac)
    try:
        ctrl = _controller_class()(env, preset=preset)
        env.reset(seed=seed)
        ctrl.reset()
        u = env.unwrapped
        data, dt = u.data, float(u.dt)
        x0 = float(data.qpos[0])
        energy, fell, n = 0.0, False, 0
        for _ in range(max_steps):
            _, _, terminated, truncated, _ = env.step(ctrl.act())
            ctrl.step_phase()
            n += 1
            # joint torque (gear x actuator force) times joint speed, over the control step
            energy += float(np.sum(np.abs(data.qfrc_actuator[6:18] * data.qvel[6:18]))) * dt
            if terminated:
                fell = True
                break
            if truncated:
                break
        t_end = n * dt
        dist = float(data.qpos[0]) - x0
        mass = info.total_mass_kg + info.payload_kg
        config = {"walker": kind, "preset": preset, "load_frac": load_frac, "heading": heading,
                  "max_steps": max_steps}  # fmt: skip
        return WalkRecord(
            walk_id=make_walk_id(FLAT, FLAT, seed, config),
            site=FLAT,
            tile_id=FLAT,
            terrain_class=None,
            heading_deg=float(heading),
            load_frac=float(load_frac),
            walker=kind,
            gait=json.dumps({"preset": preset}),
            seed=int(seed),
            fell=fell,
            t_end_s=t_end,
            distance_m=dist,
            speed_mps=dist / t_end,
            energy_J=energy,
            cot=energy / (mass * G * dist) if dist > 0 else float("nan"),
        )
    finally:
        env.close()


def walk_grid(presets, loads, seeds, max_steps: int = MAX_STEPS) -> list[WalkRecord]:
    """The gait-check grid as walk records: every preset x load x seed on flat ground."""
    return [
        walk(FLAT, 0, load, f"cpg:{p}", s, max_steps)
        for p in presets
        for load in loads
        for s in seeds
    ]
