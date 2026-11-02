"""Data types passed between pipeline stages (master deck slides 11 and 13).

Changing a type here changes a contract between Jay's and Henry's code: do it only in a PR
both of us approve.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class WalkRecord:
    """One row of the walk table (deck slide 13). Written by ``pace.sim``, read by
    ``pace.data`` and ``pace.models``. Metric definitions: ``configs/metrics.yaml``."""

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


@dataclass
class TileGrid:
    """One site as 2 m cells (deck slides 11, 18). Arrays share the same (rows, cols) shape."""

    site: str
    cell_m: float
    slope_deg: np.ndarray
    roughness_m: np.ndarray
    step_m: np.ndarray
    nodata: np.ndarray  # bool: lidar hole, never priced


@dataclass
class Route:
    """A planned route over (tile, heading) states (deck slides 11, 42)."""

    cells: list[tuple[int, int, int]]  # (row, col, heading index 0-7), start to goal
    cost: float
    expansions: int
    runtime_s: float
    planner: str = ""


@dataclass
class CostBreakdown:
    """Dollar cost of one job (deck slides 11, 53)."""

    energy: float
    time: float
    fall: float
    total: float
    trips: int = 1


@dataclass
class EvalReport:
    """Evaluation on one site (deck slides 11, 61): one row per config, 95 % intervals."""

    site: str
    seeds: list[int]
    rows: list[dict] = field(default_factory=list)  # {config, metric, mean, lo95, hi95}
    label: str = "simulation only"
