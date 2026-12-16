"""Load a real site into a grid of 2 m tiles (deck slides 11, 18).

TODO (Henry): implement ``load_site`` with rasterio (see ``lidar.py``) and ``features.py``.

Concept: USGS 3DEP 1 m lidar (public GeoTIFF) is the real ground. A site becomes a grid of
2 m tiles; one site is held out and read only at the end. Deck slide 18;
docs/project/CONCEPTS.md#build.
"""

from __future__ import annotations

from pace.core.types import TileGrid

__all__ = ["TileGrid", "load_site"]


def load_site(geotiff, cell_m: float = 2.0) -> TileGrid:
    """Read a USGS 3DEP GeoTIFF window and return its tiles (deck slide 11).

    First test (slide 11): a tilted plane gives its own slope angle.
    """
    raise NotImplementedError("pace.terrain.site.load_site: Henry")
