"""Height tiles: a patch of ground as a height grid the simulator can walk on.

A ``HeightTile`` is plain numbers (heights in meters on a square grid), so it can come from
real lidar (``pace.terrain``, Henry) or from ``synth_tile`` below (test ground with a chosen
slope, roughness and step height). ``oriented`` turns a tile so the robot's forward direction
is one of the 8 headings; ``pace.sim.model`` puts the result under the robot as a MuJoCo
heightfield.

Sizes are chosen against the Leaper's leg (hip to foot ≈ 0.45 m): the default grid is 5 cm,
about a ninth of a leg, so bumps and steps are resolved well below one stride.

Concept: lidar gives ground height on a grid; MuJoCo walks on the same kind of grid (a
heightfield). Resolution is chosen against the leg, not the map: 1 m lidar smooths out rocks
smaller than about a meter, a stated limit. Deck slide 18; docs/project/CONCEPTS.md#build.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

LEG_LENGTH_M = 0.45  # Leaper hip-to-foot length when standing
HEADINGS_DEG = (0, 45, 90, 135, 180, 225, 270, 315)
START_MARGIN_M = 1.5  # the robot starts this far in from the patch edge


@dataclass(frozen=True, eq=False)
class HeightTile:
    """A square patch of ground. ``z[row, col]`` is the height in meters at
    ``x = (col - (n-1)/2) * cell_m`` (east), ``y = (row - (n-1)/2) * cell_m`` (north)."""

    site: str
    tile_id: str
    z: np.ndarray
    cell_m: float
    slope_deg: float = float("nan")  # summary numbers, when known (used for reporting only)
    roughness_m: float = float("nan")
    step_m: float = float("nan")

    def __post_init__(self):
        z = np.asarray(self.z, dtype=float)
        if z.ndim != 2 or z.shape[0] != z.shape[1] or z.shape[0] < 4:
            raise ValueError("z must be a square 2D height grid (at least 4 x 4)")
        if not np.isfinite(z).all():
            raise ValueError("z has holes (NaN/inf); fill or drop the tile before walking it")
        if self.cell_m <= 0:
            raise ValueError("cell_m must be > 0")
        object.__setattr__(self, "z", z)

    @property
    def size_m(self) -> float:
        return (self.z.shape[0] - 1) * self.cell_m

    @property
    def half_m(self) -> float:
        return self.size_m / 2.0

    def height_at(self, x, y):
        """Ground height at (x, y) meters from the patch centre (bilinear, edges extended)."""
        n = self.z.shape[0]
        c = np.clip(np.asarray(x, dtype=float) / self.cell_m + (n - 1) / 2.0, 0, n - 1)
        r = np.clip(np.asarray(y, dtype=float) / self.cell_m + (n - 1) / 2.0, 0, n - 1)
        c0 = np.minimum(c.astype(int), n - 2)
        r0 = np.minimum(r.astype(int), n - 2)
        fc, fr = c - c0, r - r0
        z = self.z
        return (
            z[r0, c0] * (1 - fr) * (1 - fc)
            + z[r0, c0 + 1] * (1 - fr) * fc
            + z[r0 + 1, c0] * fr * (1 - fc)
            + z[r0 + 1, c0 + 1] * fr * fc
        )


def oriented(tile: HeightTile, heading_deg: float) -> HeightTile:
    """The same ground, turned so the robot's forward (+x) is ``heading_deg`` on the tile
    (0 = east / tile +x, 90 = north / tile +y, counter-clockwise)."""
    if heading_deg % 360 == 0:
        return tile
    n = tile.z.shape[0]
    half = (n - 1) / 2.0
    th = np.radians(heading_deg)
    u = (np.arange(n) - half) * tile.cell_m
    uu, vv = np.meshgrid(u, u)  # robot frame: uu forward, vv left
    x = np.cos(th) * uu - np.sin(th) * vv
    y = np.sin(th) * uu + np.cos(th) * vv
    return replace(tile, z=tile.height_at(x, y))


def refine(tile: HeightTile, cell_m: float = 0.05) -> HeightTile:
    """Resample a coarse tile (e.g. 1 m lidar) onto a fine grid the feet can feel."""
    n = int(round(tile.size_m / cell_m)) + 1
    u = (np.arange(n) - (n - 1) / 2.0) * cell_m
    x, y = np.meshgrid(u, u)
    return replace(tile, z=tile.height_at(x, y), cell_m=cell_m)


def synth_tile(
    slope_deg: float = 0.0,
    roughness_m: float = 0.0,
    step_m: float = 0.0,
    seed: int = 0,
    size_m: float = 12.0,
    cell_m: float = 0.05,
    aspect_deg: float = 0.0,
    bump_m: float = 0.15,
    step_every_m: float = 1.5,
) -> HeightTile:
    """Made-up test ground: a plane rising ``slope_deg`` towards ``aspect_deg``, plus smooth
    random bumps with RMS height ``roughness_m`` (about ``bump_m`` wide, a third of a leg),
    plus risers of ``step_m`` every ``step_every_m`` along the uphill direction.

    Not fitted to any real site: it exists so walks on known slope / roughness / step values
    can be tested before the lidar tiles arrive.
    """
    from scipy.ndimage import gaussian_filter

    if not 0 <= slope_deg < 60 or roughness_m < 0 or step_m < 0:
        raise ValueError("need 0 <= slope_deg < 60, roughness_m >= 0, step_m >= 0")
    n = int(round(size_m / cell_m)) + 1
    u = (np.arange(n) - (n - 1) / 2.0) * cell_m
    x, y = np.meshgrid(u, u)
    a = np.radians(aspect_deg)
    along = np.cos(a) * x + np.sin(a) * y  # distance in the uphill direction
    z = np.tan(np.radians(slope_deg)) * along
    if roughness_m > 0:
        rng = np.random.default_rng(seed)
        bumps = gaussian_filter(rng.standard_normal((n, n)), bump_m / cell_m, mode="wrap")
        z = z + bumps * (roughness_m / bumps.std())
    if step_m > 0:
        z = z + step_m * np.floor(along / step_every_m)
    tile_id = f"s{slope_deg:g}_r{roughness_m:g}_t{step_m:g}_a{aspect_deg:g}_{seed}"
    return HeightTile("synth", tile_id, z, cell_m, slope_deg, roughness_m, step_m)


def grid_patch(
    z: np.ndarray,
    cell_m: float,
    row: int,
    col: int,
    size_m: float,
    scale: float = 1.0,
    site: str = "real",
    fine_cell_m: float = 0.05,
) -> HeightTile:
    """Cut a square patch out of a real height grid (e.g. a 1 m lidar window) and make it a
    tile the feet can feel.

    ``z[row, col]`` is the grid as read from a GeoTIFF (row 0 = north edge); the patch is
    ``size_m`` wide (real meters) with its north-west corner at (row, col). ``scale`` shrinks
    the ground by the same factor in all three directions (slopes are kept), so features can
    be sized to the robot. Heights are made relative to the patch's lowest point.
    """
    if scale <= 0 or size_m <= 0:
        raise ValueError("scale and size_m must be > 0")
    n = int(round(size_m / cell_m)) + 1
    if row < 0 or col < 0 or row + n > z.shape[0] or col + n > z.shape[1]:
        raise ValueError(f"patch {n} cells at ({row}, {col}) is outside the {z.shape} grid")
    sub = np.asarray(z[row : row + n, col : col + n], dtype=float)[::-1]  # row 0 = south
    sub = (sub - sub.min()) * scale
    tile = HeightTile(site, f"r{row}_c{col}_s{size_m:g}_x{scale:g}", sub, cell_m * scale)
    return refine(tile, fine_cell_m)


def add_rocks(tile: HeightTile, per_m2: float = 0.3, max_height_m: float = 0.12,
              radius_m: tuple[float, float] = (0.1, 0.4), seed: int = 0,
              cluster: int = 0, cluster_m: float = 1.5) -> HeightTile:  # fmt: skip
    """Scatter made-up rocks on a tile: round mounds up to ``max_height_m`` high and
    ``radius_m`` wide, ``per_m2`` per square metre. Concept: the 1 m lidar grid smooths away
    anything smaller than about a metre, so real ground is rougher than the tile; this adds that
    missing roughness as random noise (not measured rocks). The tile is refined to 5 cm first.
    ``cluster`` > 0 groups the rocks like a real rock field: about ``cluster`` rocks around each
    of ``per_m2 / cluster`` centres per square metre, within ``cluster_m`` of it."""
    if per_m2 < 0 or max_height_m < 0:
        raise ValueError("per_m2 and max_height_m must be >= 0")
    t = refine(tile) if tile.cell_m > 0.05 + 1e-9 else tile
    n = t.z.shape[0]
    u = (np.arange(n) - (n - 1) / 2.0) * t.cell_m
    rng = np.random.default_rng(seed)
    z = np.array(t.z, dtype=float)
    count = rng.poisson(per_m2 * t.size_m**2)
    xs, ys = rng.uniform(-t.half_m, t.half_m, count), rng.uniform(-t.half_m, t.half_m, count)
    if cluster > 0:  # rock fields: rocks gather around a few centres
        centres = rng.uniform(-t.half_m, t.half_m, (max(1, round(count / cluster)), 2))
        pick = centres[rng.integers(0, len(centres), count)]
        xs, ys = (pick + rng.normal(0.0, cluster_m / 2, (count, 2))).T
    for x0, y0, h, r in zip(xs, ys,
                            rng.uniform(0.3, 1.0, count) * max_height_m,
                            rng.uniform(*radius_m, count), strict=True):  # fmt: skip
        c0, c1 = np.searchsorted(u, [x0 - 3 * r, x0 + 3 * r])
        r0, r1 = np.searchsorted(u, [y0 - 3 * r, y0 + 3 * r])
        xx, yy = np.meshgrid(u[c0:c1], u[r0:r1])
        z[r0:r1, c0:c1] += h * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * (r / 2) ** 2))
    return replace(t, z=z, tile_id=f"{t.tile_id}_rocks{per_m2:g}x{max_height_m:g}_{seed}")


def terrain_image(tile: HeightTile, size_px: int = 1024) -> np.ndarray:
    """An RGB picture of a tile like a lidar map: hillshade (sun from the north-west) tinted by
    slope (green gentle, yellow 15 deg, red 30 deg and steeper). Row 0 = south, as in ``z``."""
    from matplotlib import cm
    from matplotlib.colors import LightSource, Normalize

    step = max(1, tile.z.shape[0] // size_px)
    z = np.asarray(tile.z, dtype=float)[::step, ::step]
    gy, gx = np.gradient(z, tile.cell_m * step)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    rgb = cm.RdYlGn_r(Normalize(0, 30, clip=True)(slope))[..., :3]
    shade = LightSource(315, 45).hillshade(z[::-1], vert_exag=2, dx=tile.cell_m * step,
                                           dy=tile.cell_m * step)[::-1]  # fmt: skip
    return (np.clip(rgb * (0.35 + 0.75 * shade[..., None]), 0, 1) * 255).astype(np.uint8)
