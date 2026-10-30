"""One logged walk: run a walker on a tile with a load and record the outcome.

Deck: slide 11 (module contract), slide 13 (walk table), slide 20 (what a walk records).
Every walk the project runs goes through ``walk``, so ``WalkRecord`` is the shared contract
with ``pace.data`` (Henry). Metric definitions live in ``configs/metrics.yaml``.

TODO (Jay): implement ``walk``.
"""

from __future__ import annotations

from dataclasses import dataclass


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


def walk(tile, heading, load_frac: float, walker, seed: int) -> WalkRecord:
    """Walk ``walker`` across ``tile`` at ``heading`` carrying ``load_frac`` (deck slide 11).

    First test (slide 11): added load lands on the torso mass.
    """
    raise NotImplementedError("pace.sim.rollout.walk: Jay")
