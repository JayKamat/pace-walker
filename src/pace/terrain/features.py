"""Per-tile terrain features from a height grid (numpy only, so it is easy to test).

Concept: slope, roughness and step height per 2 m tile are the inputs the fall model and the
planner see. Slope already drives falls in our walks (uphill on 6 deg: 71 % falls
unloaded, PRELIMINARY). Deck slide 33; docs/project/CONCEPTS.md#build.
"""

from __future__ import annotations

import numpy as np


def slope_deg(z: np.ndarray, cell_m: float) -> np.ndarray:
    """Slope in degrees at every cell of a height grid (meters)."""
    if z.ndim != 2:
        raise ValueError("z must be a 2D height grid")
    dzdy, dzdx = np.gradient(z.astype(float), cell_m)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


# TODO (Henry): roughness (e.g. std of residual after a plane fit), max step height,
# tiling a site into 2 m tiles, and a procedural generator fitted to real-site statistics.
