"""Load a real site into a grid of 2 m tiles (deck slides 11, 18).

TODO (Henry): implement ``load_site`` with rasterio (see ``lidar.py``) and ``features.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TileGrid:
    """One site as 2 m cells. Arrays share the same (rows, cols) shape."""

    site: str
    cell_m: float
    slope_deg: np.ndarray
    roughness_m: np.ndarray
    step_m: np.ndarray
    nodata: np.ndarray  # bool: lidar hole, never priced


def load_site(geotiff, cell_m: float = 2.0) -> TileGrid:
    """Read a USGS 3DEP GeoTIFF window and return its tiles (deck slide 11).

    First test (slide 11): a tilted plane gives its own slope angle.
    """
    raise NotImplementedError("pace.terrain.site.load_site: Henry")
