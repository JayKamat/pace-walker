"""Terrain regions and maps: the project's own dataset format.

A map is a list of regions on flat ground. Each region has a kind, one
severity parameter and a rectangle:

    rubble  param = max rock height (m), scattered boxes inside the rectangle
    step    param = block height (m), a raised platform filling the rectangle
    dome    param = max slope (deg), a mound inscribed in the rectangle
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

KINDS = ("rubble", "step", "dome")


@dataclass
class Region:
    kind: str
    param: float
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown region kind {self.kind!r}")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("region rectangle must have x1 > x0 and y1 > y0")

    @property
    def center(self):
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    @property
    def radius(self):
        """Dome footprint radius: the circle inscribed in the rectangle."""
        return min(self.x1 - self.x0, self.y1 - self.y0) / 2

    def contains(self, x, y, margin=0.0):
        """Vectorised point test; margin inflates the footprint (robot size)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.kind == "dome":
            cx, cy = self.center
            return np.hypot(x - cx, y - cy) <= self.radius + margin
        return ((x >= self.x0 - margin) & (x <= self.x1 + margin)
                & (y >= self.y0 - margin) & (y <= self.y1 + margin))

    def geoms(self, rng: np.random.Generator) -> list[str]:
        """MuJoCo geoms that build this region on the floor."""
        color = {"rubble": "0.55 0.45 0.35 1", "step": "0.45 0.45 0.5 1", "dome": "0.5 0.55 0.4 1"}[self.kind]

        def box(x, y, z, sx, sy, sz, yaw=0.0):
            return (f'<geom type="box" conaffinity="1" condim="3" pos="{x:.3f} {y:.3f} {z:.3f}" '
                    f'size="{sx:.3f} {sy:.3f} {sz:.3f}" euler="0 0 {yaw:.1f}" rgba="{color}"/>')

        if self.param <= 0:
            return []
        if self.kind == "rubble":
            area = (self.x1 - self.x0) * (self.y1 - self.y0)
            out = []
            for _ in range(int(area * 5)):
                h = rng.uniform(0.3, 1.0) * self.param
                out.append(box(rng.uniform(self.x0, self.x1), rng.uniform(self.y0, self.y1), h / 2,
                               rng.uniform(0.04, 0.12), rng.uniform(0.04, 0.12), h / 2, rng.uniform(0, 90)))
            return out
        if self.kind == "step":
            (cx, cy), h = self.center, self.param
            return [box(cx, cy, h / 2, (self.x1 - self.x0) / 2, (self.y1 - self.y0) / 2, h / 2)]
        # dome: a large sphere sunk into the floor; its rim meets the ground at `param` degrees
        th = math.radians(min(self.param, 60.0))
        big_r = self.radius / math.sin(th)
        cx, cy = self.center
        return [f'<geom type="sphere" conaffinity="1" condim="3" pos="{cx:.3f} {cy:.3f} {-big_r * math.cos(th):.3f}" '
                f'size="{big_r:.3f}" rgba="{color}"/>']


def patch_region(kind: str, param: float) -> Region:
    """The 6 m x 6 m test patch used for data collection (robot walks across x = 3..9)."""
    return Region(kind, param, 3.0, -3.0, 9.0, 3.0)


@dataclass
class TerrainMap:
    regions: list[Region]
    goal: tuple[float, float]
    start: tuple[float, float] = (0.0, 0.0)
    xlim: tuple[float, float] = (-2.0, 30.0)
    ylim: tuple[float, float] = (-9.0, 9.0)
    cell: float = 0.5
    name: str = "map"

    @property
    def shape(self):
        return (int(round((self.ylim[1] - self.ylim[0]) / self.cell)),
                int(round((self.xlim[1] - self.xlim[0]) / self.cell)))

    def cell_centers(self):
        rows, cols = self.shape
        xs = self.xlim[0] + (np.arange(cols) + 0.5) * self.cell
        ys = self.ylim[0] + (np.arange(rows) + 0.5) * self.cell
        return np.meshgrid(xs, ys)

    def to_cell(self, x, y):
        rows, cols = self.shape
        c = int(np.clip((x - self.xlim[0]) // self.cell, 0, cols - 1))
        r = int(np.clip((y - self.ylim[0]) // self.cell, 0, rows - 1))
        return r, c

    def to_xy(self, rc):
        r, c = rc
        return self.xlim[0] + (c + 0.5) * self.cell, self.ylim[0] + (r + 0.5) * self.cell

    def region_grid(self, value_fn, margin=0.0, base=0.0):
        """Per-cell value: max of value_fn(region) over regions covering the cell (inflated by margin)."""
        X, Y = self.cell_centers()
        grid = np.full(X.shape, float(base))
        for reg in self.regions:
            mask = reg.contains(X, Y, margin)
            grid[mask] = np.maximum(grid[mask], value_fn(reg))
        return grid

    def to_dict(self):
        d = asdict(self)
        d["regions"] = [asdict(r) for r in self.regions]
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["regions"] = [Region(**r) for r in d["regions"]]
        for k in ("goal", "start", "xlim", "ylim"):
            d[k] = tuple(d[k])
        return cls(**d)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))


HARD = {"rubble": (0.06, 0.10), "step": (0.07, 0.14), "dome": (14.0, 24.0)}
MEDIUM = {"rubble": (0.035, 0.055), "step": (0.035, 0.055), "dome": (8.0, 12.0)}
MILD = {"rubble": (0.0, 0.03), "step": (0.0, 0.025), "dome": (0.0, 6.0)}


def _sample(rng, table):
    kind = KINDS[rng.integers(len(KINDS))]
    lo, hi = table[kind]
    return kind, float(rng.uniform(lo, hi))


def random_map(seed: int, name: str | None = None) -> TerrainMap:
    """A held-out evaluation map: a terrain band the robot must cross, plus scattered patches.

    The band (x = 10..16) spans the whole map height, split into 3 segments. The
    segment on the straight start-to-goal line is usually hard; at least one
    segment is mild, so a safe route always exists but may be a detour.
    """
    rng = np.random.default_rng(seed)
    goal = (26.0, float(rng.uniform(-3, 3)))
    cuts = sorted(rng.uniform(-5, 5, size=2))
    while cuts[1] - cuts[0] < 4:
        cuts = sorted(rng.uniform(-5, 5, size=2))
    edges = [-9.0, cuts[0], cuts[1], 9.0]
    y_line = goal[1] * 13 / 26                  # where the straight line crosses the band
    seg_line = int(np.searchsorted(edges[1:-1], y_line))
    mild_seg = int(rng.choice([i for i in range(3) if i != seg_line]))
    regions = []
    for i in range(3):
        if i == mild_seg:
            table = MILD
        elif i == seg_line:
            table = HARD if rng.random() < 0.8 else MEDIUM
        else:
            table = HARD if rng.random() < 0.5 else MEDIUM
        kind, p = _sample(rng, table)
        regions.append(Region(kind, round(p, 3), 10.0, edges[i], 16.0, edges[i + 1]))
    # scattered patches away from start and goal
    for _ in range(int(rng.integers(2, 4))):
        for _try in range(50):
            w, h = rng.uniform(2.5, 4.5, size=2)
            x0, y0 = rng.uniform(3, 23), rng.uniform(-8, 8 - h)
            if x0 + w > 10 and x0 < 16:
                continue  # keep the band clean
            cx, cy = x0 + w / 2, y0 + h / 2
            if min(math.dist((cx, cy), (0, 0)), math.dist((cx, cy), goal)) < 4.5:
                continue
            kind, p = _sample(rng, [HARD, MEDIUM, MILD][rng.integers(3)])
            regions.append(Region(kind, round(p, 3), round(x0, 2), round(y0, 2), round(x0 + w, 2), round(y0 + h, 2)))
            break
    return TerrainMap(regions=regions, goal=goal, name=name or f"map{seed}")
