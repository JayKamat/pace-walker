"""One logged walk: run a policy or gait on a terrain with a payload and record the outcome.

TODO (Jay): implement ``walk`` so it returns a ``WalkLog``. Every walk the project runs
goes through here, so the fields below are the shared contract with ``pace.data``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WalkLog:
    site: str
    tile_id: str
    heading_deg: float
    payload_frac: float
    gait_id: str
    seed: int
    fell: bool
    distance_m: float
    duration_s: float
    energy_j: float  # sum of |torque x joint speed| x dt (relative units)
    mean_speed_mps: float


def walk(*args, **kwargs) -> WalkLog:
    raise NotImplementedError("pace.sim.rollout.walk: Jay")
