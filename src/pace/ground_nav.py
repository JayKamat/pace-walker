"""Terrain-aware walking: the robot learns what each ground type does to it, recognises the
ground ahead, and walks around the grounds it is bad at.

Concept: per-terrain trials (each ground alone, ``pace.ground``) give a **terrain table**:
for every ground type its fall hazard per meter, speed and energy. That turns into a **cost per
meter** in time-equivalent seconds, ``c_k = 1 / v_k + C_FALL_S * lambda_k`` (``lambda_k`` = falls
per meter walked, so ``P(no fall over d) = exp(-lambda_k d)``; a fall costs ``C_FALL_S``
seconds). The robot knows where each ground is in two ways:

* **prior scan**: an earlier picture of the whole site (an aerial or earlier camera pass) run
  through the ground classifier once; the route is planned on that map before setting off;
* **live camera**: nothing known at the start (unknown cells priced like average ground); a
  forward camera sees a cone ahead (``CAM_RANGE_M``, ``CAM_HALF_DEG``), the classifier labels
  what it sees, and the route is planned again every ``REPLAN_S``.

The **ground classifier** is a small convolutional network on camera patches of the ground
(``PATCH_M`` square, ground-plane view) with random exposure, white balance, noise and blur.
The lidar height scan keeps doing its own job (slopes, steps); in this flat test field the
ground type is the camera's job. The **planner** is Dijkstra on a 0.25 m grid (8 neighbours),
cell cost inflated over the robot's width, with the walk following the route by pure pursuit.
This is a local planner for the field in front of the robot; site-scale routes are
``pace.planner``'s.

HYPOTHETICAL robot and ground models; the camera sees the simulator's painted ground
textures, far easier than real camera images. Simulation only."""

from __future__ import annotations

import functools
import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STATUS = "SIMULATION ONLY | HYPOTHETICAL ROBOT, GROUND AND CAMERA MODELS | PRELIMINARY"
C_FALL_S = 300.0  # a fall costs this many seconds of walking (stand up, check, re-plan)
PX_PER_M = 48.0  # ground picture resolution
PATCH_M, PATCH_PX = 0.5, 24  # camera patch (ground-plane view) and its size for the classifier
CAM_RANGE_M, CAM_NEAR_M, CAM_HALF_DEG = 4.0, 0.6, 35.0
REPLAN_S = 1.0
FELT_COST = 15.0  # s/m where the feet felt slippery or soft ground (about sand's cost)
SWITCH = 0.85  # take a new route only if it costs less than this share of the current one
TURN_MAX = 0.4  # rad/s: sharp turns tip the loaded carrier
PAYLOAD_KG = 110.0  # trials' payload
RATED_SCALE = 1.0  # what-if: knee/hip rated torque x this (better motor cooling)
KEEP_OUT_FALLS_PER_M = 0.01  # grounds above this fall hazard (per m) are kept out of ...
KEEP_OUT_S = 200.0  # ... by adding this cost (s/m): crossed only if there is no other way
SOFT_TURN_COST, SOFT_TURN_MAX = 1e9, 0.4  # on ground costing more than this (s/m), turn gently
SCAN_VIEWS = 3  # looks per block in the prior scan
FEEL_REPLAN = False  # prior scan: re-plan when the feet find bad ground the scan missed
Y_LIM = 7.5  # m: how far the route may stray from the centre line
REFLEX = None  # SlipGovernor settings; None = ADAPT_REFLEX walking straight, off on planned
# routes (slowing on a route the map already priced made more turning falls and cost 30 s)
REFLEX_OFF = (("gain", 0.0), ("floor", 1.0))
HEAT_SLOW, HEAT_STOP, HEAT_GO = 1.0, 2.0, 0.0  # heat guard (share of rated torque): slow from
# HEAT_SLOW (to half speed and half turn rate at HEAT_STOP), stand still above HEAT_STOP until
# back under HEAT_GO. Defaults: off
R_MIN = 0.0  # m: smallest turn radius (yaw rate <= speed / R_MIN); 0 = no limit
FIELD = dict(length_m=34.0, width_m=16.0, x0=-3.0)  # the test field (world meters)
GOAL_X = 28.0
ROBOT_HALF_W = 0.5  # inflate costs this far either side (the carrier is ~0.6 m wide)
TABLE_FILE = Path("configs/ground_costs_110kg.json")


# --- terrain table --------------------------------------------------------------------------


def terrain_table(rows: list[dict], mode: str, c_fall_s: float = C_FALL_S) -> dict:
    """Per ground type, from ``pace.ground.walk`` rows on uniform grounds (case = type name):
    fall rate, falls per meter (``(falls + 0.5) / meters``, never 0), speed, cost of transport
    and cost per meter ``1 / v + c_fall_s * lambda``."""
    out = {}
    for k in sorted({r["case"] for r in rows if r["mode"] == mode}):
        rs = [r for r in rows if r["mode"] == mode and r["case"] == k]
        falls = sum(bool(r["fell"]) for r in rs)
        meters = sum(max(float(r["distance_m"]), 0.0) for r in rs)
        lam = (falls + 0.5) / max(meters, 1.0)
        v = float(np.mean([r["speed_mps"] for r in rs]))
        out[k] = {
            "walks": len(rs),
            "fall_rate": falls / len(rs),
            "falls_per_m": lam,
            "speed_mps": v,
            "cot": float(np.median([r["cot"] for r in rs])),
            "cost_s_per_m": 1.0 / max(v, 0.05) + c_fall_s * lam,
        }
    return out


def load_table(path=TABLE_FILE, c_fall_s: float | None = None) -> dict:
    """The terrain table; ``c_fall_s`` re-prices a fall (seconds) in every ground's cost."""
    t = json.loads(Path(path).read_text())["grounds"]
    if c_fall_s is not None:
        for v in t.values():
            v["cost_s_per_m"] = 1.0 / max(v["speed_mps"], 0.05) + c_fall_s * v["falls_per_m"]
    return t


# --- camera ground classifier ---------------------------------------------------------------


def field_tile(size_m: float = 44.0):
    from pace.sim.ground import ramp_tile

    return ramp_tile(0.0, size_m=size_m, cell_m=0.25)


def field_map(seed: int, hazard: float = 0.7, cell_m: float = 0.25):
    """A mixed test field: blobs 1.5-4 m of every ground type, firm start and finish (the
    same blobs at any ``cell_m``; films use 0.1 m for smooth edges)."""
    from pace.sim.ground import GroundMap

    g = GroundMap.patchwork(np.random.default_rng(seed), blob_m=(1.5, 4.0),
                            firm_share=1 - hazard, start_m=1.0, cell_m=cell_m,
                            **FIELD)  # fmt: skip
    x, _ = g._xy()
    g.grid[x > GOAL_X - 1.0] = 0
    return g


class Picture:
    """The painted ground (``pace.sim.ground.ground_image``) with world -> pixel lookup."""

    def __init__(self, gmap, tile, seed: int = 0):
        from pace.sim.go1 import START_MARGIN_M
        from pace.sim.ground import ground_image

        self.x0 = -tile.half_m + START_MARGIN_M  # tile x of world x = 0 (start "west")
        self.half = tile.half_m
        self.img = ground_image(gmap, tile, self.x0, px_per_m=PX_PER_M, seed=seed)

    def patch(self, x: float, y: float, rng=None) -> np.ndarray:
        """``PATCH_PX`` square RGB float patch (0-1) of the ground centred at world (x, y), as a
        camera would see it after projecting to the ground plane (with random exposure, white
        balance, sensor noise and blur when ``rng`` is given)."""

        n = self.img.shape[0]
        half = int(PATCH_M * PX_PER_M / 2)
        c = int((x + self.x0 + self.half) * PX_PER_M)
        r = int((y + self.half) * PX_PER_M)
        r0, c0 = np.clip(r - half, 0, n - 2 * half), np.clip(c - half, 0, n - 2 * half)
        return self._finish(self.img[r0 : r0 + 2 * half, c0 : c0 + 2 * half], rng)

    @staticmethod
    def _finish(crop: np.ndarray, rng) -> np.ndarray:
        from PIL import Image

        p = np.asarray(Image.fromarray(crop).resize((PATCH_PX, PATCH_PX)), np.float32) / 255
        if rng is not None:
            p = p * rng.uniform(0.7, 1.3) * rng.uniform(0.92, 1.08, 3)
            if rng.random() < 0.5:  # motion / focus blur
                from scipy.ndimage import gaussian_filter

                p = gaussian_filter(p, (rng.uniform(0.3, 1.2), rng.uniform(0.3, 1.2), 0))
            p = p + rng.normal(0, 0.025, p.shape)
        return np.clip(p, 0, 1).astype(np.float32)


def classifier_net(n_out: int, width: int = 16):
    """Three conv blocks (``width``, 2x, 2x channels), global average pool, linear."""
    nn = __import__("torch").nn
    w = width
    return nn.Sequential(
        nn.Conv2d(3, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2 * w, n_out),
    ) if w != 16 else nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(32, n_out),
    )  # fmt: skip


def _patches(job):
    """Labelled camera patches from one random field (worker job: (seed, n))."""
    seed, n = job
    rng = np.random.default_rng(seed)
    gmap = field_map(seed, hazard=0.9)
    pic = Picture(gmap, field_tile(), seed=seed)
    from pace.sim.ground import KINDS

    xs, ys = [], []
    for _ in range(n):
        x = rng.uniform(1.0, GOAL_X - 1.5)
        y = rng.uniform(-7.0, 7.0)
        xs.append(pic.patch(x, y, rng))
        ys.append(KINDS.index(gmap.kinds[gmap.at(x, y)]))
    return np.stack(xs), np.array(ys)


def train_classifier(train_seeds, test_seeds, per_field: int = 1500, epochs: int = 8,
                     workers: int = 4, width: int = 16, echo=print) -> dict:  # fmt: skip
    """Trains the ground classifier; returns weights, accuracy and the confusion matrix."""
    import torch

    from pace.parallel import map_jobs
    from pace.sim.ground import KINDS

    data = map_jobs(_patches, [(s, per_field) for s in [*train_seeds, *test_seeds]],
                    workers=workers)  # fmt: skip
    k = len(train_seeds)
    x = torch.as_tensor(np.concatenate([d[0] for d in data[:k]])).permute(0, 3, 1, 2)
    y = torch.as_tensor(np.concatenate([d[1] for d in data[:k]]))
    xt = torch.as_tensor(np.concatenate([d[0] for d in data[k:]])).permute(0, 3, 1, 2)
    yt = np.concatenate([d[1] for d in data[k:]])
    torch.manual_seed(0)
    net = classifier_net(len(KINDS), width)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 256):
            b = perm[i : i + 256]
            loss = torch.nn.functional.cross_entropy(net(x[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(xt[i : i + 2048]) for i in range(0, len(xt), 2048)])
            pred = pred.argmax(1).numpy()
        echo(f"epoch {ep + 1}: test accuracy {100 * np.mean(pred == yt):.1f} %")
    conf = np.zeros((len(KINDS), len(KINDS)), int)
    np.add.at(conf, (yt, pred), 1)
    return {"net": net.state_dict(), "kinds": KINDS, "width": width,
            "accuracy": float(np.mean(pred == yt)),
            "confusion": conf.tolist(), "n_train": len(x), "n_test": len(yt)}  # fmt: skip


class Classifier:
    def __init__(self, path):
        import torch

        d = torch.load(path, weights_only=False)
        self.kinds = tuple(d["kinds"])
        self.net = classifier_net(len(self.kinds), int(d.get("width", 16)))
        self.net.load_state_dict(d["net"])
        self.net.eval()

    def probs(self, patches: np.ndarray) -> np.ndarray:
        """(n, kinds) probabilities of each ground type for each patch."""
        import torch

        x = torch.as_tensor(np.asarray(patches)).permute(0, 3, 1, 2)
        with torch.no_grad():  # in batches: a whole site at once would not fit in memory
            out = [torch.softmax(self.net(x[i : i + 4096]), 1) for i in range(0, len(x), 4096)]
        return torch.cat(out).numpy() if out else np.zeros((0, len(self.kinds)), np.float32)

    def __call__(self, patches: np.ndarray) -> np.ndarray:
        if len(patches) == 0:
            return np.zeros(0, int)
        return self.probs(patches).argmax(1)


# --- what the robot knows, and the route ----------------------------------------------------


class Knowledge:
    """The robot's ground map on the field grid: a type index per cell, -1 = not seen yet."""

    def __init__(self, gmap, costs: dict):
        from pace.sim.ground import KINDS

        self.g = gmap
        self.kind = -np.ones(gmap.grid.shape, int)
        self.votes = np.zeros((*gmap.grid.shape, len(KINDS)), np.float32)  # summed sightings
        self.felt = np.zeros(gmap.grid.shape)  # extra cost where the feet felt bad ground
        self.cost_of = np.array([costs.get(k, {}).get("cost_s_per_m", np.nan) for k in KINDS])
        risky = np.array([costs.get(k, {}).get("falls_per_m", 0.0) > KEEP_OUT_FALLS_PER_M
                          for k in KINDS])  # fmt: skip
        self.cost_of = self.cost_of + KEEP_OUT_S * risky
        known = self.cost_of[np.isfinite(self.cost_of)]
        self.unknown_cost = float(np.median(known))  # unseen ground: priced like a typical one
        self.cost_of[~np.isfinite(self.cost_of)] = float(known.max())

    def cell(self, x, y):
        return (int((y - self.g.y0) / self.g.cell_m), int((x - self.g.x0) / self.g.cell_m))

    def see(self, cells, kinds) -> None:
        for (r, c), k in zip(cells, kinds, strict=True):
            if 0 <= r < self.kind.shape[0] and 0 <= c < self.kind.shape[1]:
                self.kind[r, c] = k

    def scan_all(self, pic: Picture, clf: Classifier, rng, block_m: float = 0.5,
                 views: int = 1) -> None:  # fmt: skip
        """Prior scan: classify the whole field once, one patch per ``block_m`` square, each
        seen ``views`` times (slightly shifted, new exposure) and the probabilities summed."""
        for v in range(views):
            off = (0.0, 0.0) if v == 0 else tuple(rng.uniform(-0.12, 0.12, 2))
            self._scan_once(pic, clf, rng, block_m, off)

    def _scan_once(self, pic, clf, rng, block_m, off) -> None:
        g, cells, patches = self.g, [], []
        step = max(1, int(round(block_m / g.cell_m)))
        for r in range(0, g.grid.shape[0], step):
            for c in range(0, g.grid.shape[1], step):
                x = g.x0 + (c + step / 2) * g.cell_m
                y = g.y0 + (r + step / 2) * g.cell_m
                cells.append((r, c))
                patches.append(pic.patch(x + off[0], y + off[1], rng))
        self._add(cells, clf.probs(np.stack(patches)), step)

    def _add(self, cells, probs, step) -> None:
        """Adds sightings (class probabilities per block); a cell's type is its most likely
        one, its cost the expected cost over the types it could be."""
        for (r, c), p in zip(cells, probs, strict=True):
            if 0 <= r < self.kind.shape[0] and 0 <= c < self.kind.shape[1]:
                v = self.votes[r : r + step, c : c + step]
                v += p
                self.kind[r : r + step, c : c + step] = v.argmax(-1)

    def camera(self, pic: Picture, clf: Classifier, x, y, yaw, rng, block_m: float = 0.5):
        """Live camera: classify the blocks in the cone ahead; returns the world points seen."""
        g = self.g
        step = max(1, int(round(block_m / g.cell_m)))
        cells, patches, pts = [], [], []
        for d in np.arange(CAM_NEAR_M, CAM_RANGE_M + 1e-6, block_m):
            n = max(1, int(2 * d * math.tan(math.radians(CAM_HALF_DEG)) / block_m))
            for a in np.linspace(-CAM_HALF_DEG, CAM_HALF_DEG, n + 1):
                px = x + d * math.cos(yaw + math.radians(a))
                py = y + d * math.sin(yaw + math.radians(a))
                r, c = self.cell(px, py)
                r, c = r - r % step, c - c % step
                if (r, c) in cells:
                    continue
                cells.append((r, c))
                patches.append(pic.patch(px, py, rng))
                pts.append((px, py))
        if patches:
            self._add(cells, clf.probs(np.stack(patches)), step)
        return pts

    def feel(self, x, y, est: np.ndarray, radius_m: float = 1.0) -> bool:
        """The feet's verdict (adaptation module estimate ``est``, pace.sim.go1.EXT_N
        layout): slippery (grip < 0.3) or soft (sinkage > 3 cm) ground here is priced at
        least ``FELT_COST`` around the robot, whatever the camera said."""
        mu = 0.6 + 0.3 * float(np.mean(est[:4]))
        z = 0.05 * float(np.mean(est[4:]))
        if mu >= 0.3 and z <= 0.03:
            return False
        g = self.g
        r0, c0 = self.cell(x, y)
        n = int(radius_m / g.cell_m)
        rr, cc = np.ogrid[-n : n + 1, -n : n + 1]
        disc = rr**2 + cc**2 <= n * n
        r1, c1 = max(r0 - n, 0), max(c0 - n, 0)
        sub = self.felt[r1 : r0 + n + 1, c1 : c0 + n + 1]
        d = disc[r1 - (r0 - n) : r1 - (r0 - n) + sub.shape[0],
                 c1 - (c0 - n) : c1 - (c0 - n) + sub.shape[1]]  # fmt: skip
        sub[d] = FELT_COST
        return True

    def cost_grid(self, inflate: bool = True) -> np.ndarray:
        from scipy.ndimage import maximum_filter

        tot = self.votes.sum(-1)
        expect = (self.votes @ self.cost_of) / np.maximum(tot, 1e-9)
        c = np.where(tot > 0, expect, self.unknown_cost)
        c = np.maximum(c, self.felt)
        if not inflate:
            return c
        w = 2 * int(round(ROBOT_HALF_W / self.g.cell_m)) + 1
        return maximum_filter(c, size=w)  # the robot's whole width must cross the cell


def here_cost(know, x: float, y: float) -> float:
    """The known (uninflated) cost of the cell at world (x, y); 0 off the map."""
    r, c = know.cell(x, y)
    if not (0 <= r < know.kind.shape[0] and 0 <= c < know.kind.shape[1]):
        return 0.0
    v = know.votes[r, c]
    cost = float(v @ know.cost_of / v.sum()) if v.sum() > 0 else know.unknown_cost
    return max(cost, float(know.felt[r, c]))


def plan(cost: np.ndarray, gmap, start_xy, goal_x: float, y_lim: float = 6.0,
         y_range: tuple | None = None) -> np.ndarray:  # fmt: skip
    """Least-cost route (Dijkstra, 8 neighbours, edge cost = mean cell cost x length) from
    ``start_xy`` to any cell at ``goal_x`` with ``|y| <= y_lim``; world (x, y) points."""
    nr, nc = cost.shape
    h = gmap.cell_m
    ys = gmap.y0 + (np.arange(nr) + 0.5) * h
    lo, hi = y_range if y_range is not None else (-y_lim, y_lim)
    rows_ok = (ys >= lo) & (ys <= hi)
    gc = int((goal_x - gmap.x0) / h)
    dist = np.full(cost.shape, np.inf)
    prev = -np.ones(cost.shape + (2,), int)
    sr = int(np.clip((start_xy[1] - gmap.y0) / h, 0, nr - 1))
    sc = int(np.clip((start_xy[0] - gmap.x0) / h, 0, nc - 1))
    dist[sr, sc] = 0.0
    pq = [(0.0, sr, sc)]
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    end = None
    while pq:
        d, r, c = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        if c >= gc:
            end = (r, c)
            break
        for dr, dc in nb:
            rr, cc = r + dr, c + dc
            if 0 <= rr < nr and 0 <= cc < nc and rows_ok[rr]:
                nd = d + 0.5 * (cost[r, c] + cost[rr, cc]) * h * math.hypot(dr, dc)
                if nd < dist[rr, cc]:
                    dist[rr, cc] = nd
                    prev[rr, cc] = (r, c)
                    heapq.heappush(pq, (nd, rr, cc))
    path = [end]
    while path[-1] != (sr, sc):
        path.append(tuple(prev[path[-1]]))
    path = path[::-1]
    pts = np.array([(gmap.x0 + (c + 0.5) * h, gmap.y0 + (r + 0.5) * h) for r, c in path])
    pts[0] = start_xy
    return _smooth(pts)


def route_cost(cost: np.ndarray, gmap, pts: np.ndarray) -> float:
    """Cost of walking ``pts`` on the cost grid (cell cost x segment length)."""
    if len(pts) < 2:
        return 0.0
    mid = 0.5 * (pts[1:] + pts[:-1])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    r = np.clip(((mid[:, 1] - gmap.y0) / gmap.cell_m).astype(int), 0, cost.shape[0] - 1)
    c = np.clip(((mid[:, 0] - gmap.x0) / gmap.cell_m).astype(int), 0, cost.shape[1] - 1)
    return float(np.sum(cost[r, c] * seg))


def _smooth(pts: np.ndarray, k: int = 9) -> np.ndarray:
    if len(pts) < 2 * k:
        return pts
    ker = np.ones(k) / k
    out = pts.copy()
    for j in range(2):
        out[k // 2 : -(k // 2), j] = np.convolve(pts[:, j], ker, mode="valid")
    return out


# --- a walk across the field ----------------------------------------------------------------


@dataclass(frozen=True)
class Nav:
    """How the robot picks its way: ``straight`` (no ground knowledge), ``prior`` (route on
    the classified prior scan), ``camera`` (live camera and feet, replanning) or ``both``
    (prior scan, then corrected live by the camera and the feet)."""

    name: str
    know: str  # straight | prior | camera


NAVS = (Nav("straight line", "straight"), Nav("prior scan route", "prior"),
        Nav("live camera route", "camera"), Nav("prior scan + live camera", "both"))  # fmt: skip


class FieldWalk:
    """The carrier crossing a test field (``field_map(seed)``) to ``GOAL_X`` with the
    estimate-driven slip reflex (``pace.ground.ADAPT_REFLEX``); stood up again after a fall."""

    def __init__(self, seed: int, nav: Nav, costs: dict, classifier: str, adapt: str,
                 payload_kg: float = 110.0, policy: str = "", cinematic: bool = False,
                 picture: bool = False, cell_m: float = 0.25):  # fmt: skip
        from pace.ground import ADAPT_REFLEX, CARRIER_KG, LIDAR_WALKER, SPEED
        from pace.registry import ROBOTS, WALKERS
        from pace.sim.ground import GroundEnv, SlipGovernor
        from pace.train.adapt import Adapter

        self.seed, self.nav, self.speed = seed, nav, SPEED
        self.rng = np.random.default_rng(seed + 77)
        plan_map, tile, floor = self._world(seed, cell_m, picture)
        extra = {"floor_picture": floor} if picture else {}
        if RATED_SCALE != 1.0:
            from pace.registry import HL_COOL_RATED_NM

            extra["motor_rated_nm"] = HL_COOL_RATED_NM * RATED_SCALE
        self.env, _ = ROBOTS.get("go1_hl_cool")(
            payload_kg / CARRIER_KG, terrain=tile, start="west", max_steps=10**9,
            payload_layout="panniers", noise=True, height_scan=True, cinematic=cinematic,
            command=(SPEED, 0.0, 0.0), visual=cinematic, **extra,
        )  # fmt: skip
        self.tile = tile
        self.genv = GroundEnv(self.env, self.gmap, seed=seed)
        self.walker = WALKERS.get("go1_ppo")(self.env, policy or LIDAR_WALKER)
        self.adapter = Adapter(adapt)
        reflex = (
            REFLEX
            if REFLEX is not None
            else (ADAPT_REFLEX if nav.know == "straight" else REFLEX_OFF)
        )
        self.gov = SlipGovernor(**dict(reflex))
        self.know = Knowledge(plan_map, costs)
        self.know.cost_of = self.know.cost_of + self._avoid_cost()
        self.clf = Classifier(classifier) if nav.know != "straight" else None
        self.genv.reset(seed=seed)
        self.dt = float(self.env.dt)
        self.t = self.work = self.on_bad = 0.0
        self.falls, self.replans, self._fallen = 0, 0, False
        self.fall_log: list[dict] = []  # where and on what each fall happened
        self._cooling, self.cool_s = False, 0.0
        self.seen: list = []
        self.follow = None
        self.time_on: dict[str, float] = {}
        self.trace: list[tuple] = []
        if nav.know in ("prior", "both"):
            self.know.scan_all(self.pic, self.clf, self.rng, views=SCAN_VIEWS)
        self.extra_cost = self._extra_cost(plan_map)
        self._replan()

    goal_x, y_range = GOAL_X, None

    def _world(self, seed: int, cell_m: float, picture: bool):
        """Sets ``self.gmap`` (what the feet stand on) and ``self.pic`` (what the camera sees);
        returns the planner's grid, the terrain tile and the floor picture."""
        self.gmap = field_map(seed, cell_m=cell_m)
        plan_map = field_map(seed) if cell_m != 0.25 else self.gmap
        tile = field_tile()
        self.pic = Picture(self.gmap, tile, seed=seed)
        return plan_map, tile, self.pic.img

    def _avoid_cost(self) -> np.ndarray | float:
        """Extra cost per ground type (s/m); none on the test fields."""
        return 0.0

    def _extra_cost(self, plan_map) -> np.ndarray | float:
        """Cost (s/m) the planner adds to the ground's own (the field is flat: none)."""
        return 0.0

    def _straight(self, x: float, y: float) -> np.ndarray:
        """The ground-blind route."""
        return np.linspace([x, y], [GOAL_X, 0.0], 40)

    def _replan(self) -> None:
        from pace.core.geometry import RouteFollower

        x, y = float(self.env.data.qpos[0]), float(self.env.data.qpos[1])
        if self.nav.know == "straight":
            pts = self._straight(x, y)
        else:
            cost = self.know.cost_grid() + self.extra_cost
            pm = self.know.g
            pts = plan(cost, pm, (x, y), self.goal_x, y_lim=Y_LIM, y_range=self.y_range)
            if getattr(self, "follow", None) is not None:  # keep the route unless clearly worse
                rest = np.vstack([[x, y], self.route[self.follow.i :]])
                if route_cost(cost, pm, pts) > SWITCH * route_cost(cost, pm, rest):
                    return
        self.route = pts
        self.follow = RouteFollower(pts)
        self.follow.LOOKAHEAD_M = 2.5
        self.replans += 1

    @property
    def done(self) -> bool:
        return float(self.env.data.qpos[0]) >= self.goal_x - 0.5

    def heat(self) -> float:
        """Hottest motor's running RMS torque as a share of its rated torque (1 = derates)."""
        env = self.env
        return float(np.max(np.sqrt(env.heat) / env.motor_rated_nm))

    def yaw(self) -> float:
        q = self.env.data.qpos
        return math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))

    def step(self) -> None:
        from pace.sim.go1 import FALL_UPRIGHT

        env, d = self.env, self.env.data
        x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), self.yaw()
        if self._fallen:  # stood up half a meter along the route
            self._fallen = False
            p = self.follow.restart_point(0.5)
            env.place(float(p[0]), float(p[1]), yaw)
            self.gov.reset()
            self.adapter.reset()
            x, y = float(p[0]), float(p[1])
        k = int(round(self.t / self.dt))
        live = self.nav.know in ("camera", "both")
        if live and k % int(round(0.5 / self.dt)) == 0:
            self.seen = self.know.camera(self.pic, self.clf, x, y, yaw, self.rng)
        if live and k % int(round(REPLAN_S / self.dt)) == 0 and k > 0:
            self._replan()
        err = (self.follow.target_yaw((x, y)) - yaw + math.pi) % (2 * math.pi) - math.pi
        f = self.gov.update(self.genv, self.dt)
        slow = max(0.3, math.cos(err) ** 2)  # slow down in sharp turns
        v_cmd = self.speed * f * slow
        cap = min(TURN_MAX, v_cmd / R_MIN) if R_MIN > 0 else TURN_MAX  # wide turns when slow
        h = self.heat()
        if self._cooling or h > HEAT_STOP:  # motors near derating: stand still and cool
            self._cooling = h > HEAT_GO
            self.cool_s += self.dt
            v_cmd, cap = 0.0, 0.0
        elif h > HEAT_SLOW:
            k_h = 1.0 - 0.5 * (h - HEAT_SLOW) / max(HEAT_STOP - HEAT_SLOW, 1e-6)
            v_cmd, cap = v_cmd * k_h, cap * k_h
        soft = self.nav.know != "straight" and SOFT_TURN_COST < 1e9
        if soft and here_cost(self.know, x, y) > SOFT_TURN_COST:  # soft/slick: no sharp turns
            cap = min(cap, SOFT_TURN_MAX)
        turn = float(np.clip(1.5 * err, -cap, cap))
        env.set_command((v_cmd, 0.0, turn))
        est = self.adapter.update(env)
        if (live or FEEL_REPLAN) and k % 10 == 0 and self.nav.know != "straight":
            r, c = self.know.cell(x, y)
            before = self.know.felt[r, c] if 0 <= r < self.know.felt.shape[0] else 0.0
            if self.know.feel(x, y, est) and before == 0 and FEEL_REPLAN and not live:
                self._replan()
        self.genv.step(self.walker.act())
        self.t += self.dt
        self.max_heat = max(getattr(self, "max_heat", 0.0), h)
        self.work += float(np.sum(np.abs(d.actuator_force * d.qvel[env.vj]))) * self.dt
        g = self.gmap.kinds[self.gmap.at(x, y)]
        self.time_on[g] = self.time_on.get(g, 0.0) + self.dt
        if k % int(round(0.25 / self.dt)) == 0:  # where it was, for maps
            self.trace.append((round(self.t, 3), round(x, 3), round(y, 3), self.falls))
        if env.upright() < FALL_UPRIGHT:
            self.falls += 1
            self._fallen = True
            r, c = self.know.cell(x, y)
            seen = int(self.know.kind[r, c]) if 0 <= r < self.know.kind.shape[0] else -1
            from pace.sim.ground import KINDS

            self.fall_log.append({"t": self.t, "x": x, "y": y, "ground": g,
                                  "thought": KINDS[seen] if seen >= 0 else "unseen",
                                  "turn": turn, "factor": f,
                                  "heat": float(np.max(np.sqrt(env.heat) / env.motor_rated_nm)),
                                  "derated": int(np.sum(env.derated))})  # fmt: skip

    def run(self, max_s: float = 180.0) -> dict:
        while not self.done and self.t < max_s:
            self.step()
        m = float(self.env.model.body_mass.sum())
        dist = max(float(self.env.data.qpos[0]), 0.5)
        out = {"seed": self.seed, "nav": self.nav.name, "reached": self.done,
               "time_s": self.t, "falls": self.falls, "replans": self.replans,
               "energy_kj": self.work / 1e3, "cot": self.work / (m * 9.81 * dist),
               "progress_m": float(self.env.data.qpos[0]), "time_on": self.time_on,
               "fall_log": self.fall_log, "cool_s": self.cool_s,
               "max_heat": float(getattr(self, "max_heat", 0.0)),
               "trace": self.trace}  # fmt: skip
        self.env.close()
        return out


def field_job(job) -> dict:
    """Worker: ``job = (seed, nav, costs, classifier, adapt, max_s)``."""
    import torch

    torch.set_num_threads(1)
    seed, nav, costs, clf, adapt, max_s = job
    return FieldWalk(seed, nav, costs, clf, adapt, payload_kg=PAYLOAD_KG).run(max_s)


# --- job A over the Quincy lidar ------------------------------------------------------------
JOB_KM = dict(firm_share=0.45, blob_m=(2.5, 7.0))  # ground blobs painted along job A
JOB_Y = (-12.0, 52.0)  # m: the strip either side of job A's slope route that gets ground types
JOB_WIN_M = 64.0  # camera-picture windows for the prior scan (48 px/m each)
JOB_FLOOR_PX_PER_M = 10.0  # the film's floor picture (the whole 380 m patch)
JOB_BAND_M = 8.0  # the ground planner stays within this of the site's slope route ...
JOB_BAND_S = 500.0  # ... (cost added outside it, s/m): off it, unpriced slopes tip the carrier
JOB_OFF_S = 15.0  # s/m added per meter away from the slope route inside the band


@functools.cache
def job_a():
    """Job A's terrain and least-cost (slope-only) route (``pace.play.quincy_job``)."""
    from pace.play import quincy_job

    tile, xy, _ = quincy_job("A", "least_cost")
    return tile, xy


JOB_LAYOUT = "random"  # "random": blobs of every type anywhere; "curated": by the land's shape
JOB_AVOID = ("ice", "snow", "mud", "loose_rock", "sand", "grass", "wet_grass", "moss", "puddle")
JOB_AVOID_S = 0.0  # s/m added to JOB_AVOID grounds on job A (hard keep-out when large)
JOB_STEEP_DEG, JOB_STEEP_S = 90.0, 0.0  # cells steeper than this (2 m slope) cost this more


def job_curated(seed: int):
    """A curated ground layout along job A: grounds placed by the shape of the land (lidar),
    troublesome ones rare. Blobs 3-8 m; each blob's type from its centre: puddles or mud in
    hollows (0.5 m below the ground around), snow or ice on the highest 6 %, loose rock on
    slopes over 14 degrees, grass / moss / sand meadows on flat ground over 6 m off the slope
    route; elsewhere firm dirt, gravel, clay, wet rock (on slopes over 8 degrees). A made-up but
    plausible layout for films, not a survey."""
    import dataclasses

    from scipy.ndimage import distance_transform_edt, gaussian_filter

    from pace.sim.go1 import start_x
    from pace.sim.ground import GroundMap

    rng = np.random.default_rng(seed)
    tile, xy = job_a()
    goal = float(xy[-1, 0])
    kinds = ("firm", "gravel", "clay", "wet_rock", "puddle", "mud", "snow", "ice", "loose_rock",
             "grass", "moss", "wet_grass", "sand")  # fmt: skip
    g = GroundMap._blank(kinds, length_m=goal + 8.0, width_m=JOB_Y[1] - JOB_Y[0], cell_m=0.25,
                         x0=-3.0, name="job_a_curated", tags={"layout": "curated"})  # fmt: skip
    g = dataclasses.replace(g, y0=JOB_Y[0])
    x, y = g._xy()
    tx = x + start_x(tile, "west")
    z = tile.height_at(tx, y)
    gx = (tile.height_at(tx + 1, y) - tile.height_at(tx - 1, y)) / 2
    gy = (tile.height_at(tx, y + 1) - tile.height_at(tx, y - 1)) / 2
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    hollow = z - gaussian_filter(z, 8.0 / g.cell_m)
    high = z > np.quantile(z, 0.94)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    u = np.arange(0.0, s[-1], g.cell_m / 2)
    on = np.ones(g.grid.shape, bool)
    r = ((np.interp(u, s, xy[:, 1]) - g.y0) / g.cell_m).astype(int)
    c = ((np.interp(u, s, xy[:, 0]) - g.x0) / g.cell_m).astype(int)
    ok = (r >= 0) & (r < on.shape[0]) & (c >= 0) & (c < on.shape[1])
    on[r[ok], c[ok]] = False
    off = distance_transform_edt(on) * g.cell_m
    n = int(x.size * g.cell_m**2 / 5.5**2)
    pr, pc = rng.integers(0, g.grid.shape[0], n), rng.integers(0, g.grid.shape[1], n)
    k = kinds.index
    types = np.zeros(n, int)
    for i, (a, b) in enumerate(zip(pr, pc, strict=True)):
        u = rng.random()
        if hollow[a, b] < -0.5:
            types[i] = k("puddle") if u < 0.3 else k("mud") if u < 0.5 else 0
        elif high[a, b]:
            types[i] = k("snow") if u < 0.4 else k("ice") if u < 0.55 else 0
        elif slope[a, b] > 14:
            types[i] = k("loose_rock") if u < 0.5 else k("wet_rock")
        elif slope[a, b] < 5 and off[a, b] > 6:
            types[i] = (k("grass") if u < 0.25 else k("moss") if u < 0.35 else
                        k("wet_grass") if u < 0.42 else k("sand") if u < 0.5 else 0)  # fmt: skip
        else:
            types[i] = (k("gravel") if u < 0.25 else k("clay") if u < 0.33 else
                        k("wet_rock") if u < 0.4 and slope[a, b] > 8 else 0)  # fmt: skip
    w = rng.uniform(3.0, 8.0, n) ** 2
    sx, sy = x[pr, pc], y[pr, pc]
    for r0 in range(0, x.shape[0], 16):
        d = (x[r0 : r0 + 16, :, None] - sx) ** 2 + (y[r0 : r0 + 16, :, None] - sy) ** 2
        g.grid[r0 : r0 + 16] = types[np.argmin(d.astype(np.float32) / w, axis=-1)]
    g.grid[(x < 1.0) | (x > goal - 2.0)] = 0
    return g


def job_map(seed: int):
    """Ground blobs of every type along job A (world meters, robot start = origin);
    ``JOB_LAYOUT = "curated"``: ``job_curated``."""
    import dataclasses

    from pace.sim.ground import GroundMap

    if JOB_LAYOUT == "curated":
        return job_curated(seed)
    _, xy = job_a()
    goal = float(xy[-1, 0])
    g = GroundMap.patchwork(np.random.default_rng(seed), start_m=1.0, cell_m=0.25,
                            length_m=goal + 8.0, width_m=JOB_Y[1] - JOB_Y[0], x0=-3.0,
                            **JOB_KM)  # fmt: skip
    g = dataclasses.replace(g, y0=JOB_Y[0], name="job_a")
    x, _ = g._xy()
    g.grid[x > goal - 2.0] = 0
    return g


class JobPicture(Picture):
    """The painted ground along job A for the camera: square windows at ``PX_PER_M`` (the whole
    380 m patch at that resolution would not fit in memory)."""

    def __init__(self, gmap, seed: int = 0):
        import dataclasses
        from types import SimpleNamespace

        from pace.sim.ground import ground_image

        s = JOB_WIN_M
        self.cy = 0.5 * (JOB_Y[0] + JOB_Y[1])
        self.x_lo = gmap.x0
        span = gmap.grid.shape[1] * gmap.cell_m
        self.cxs = [self.x_lo + s / 2 + s * k for k in range(int(math.ceil(span / s)))]
        win = SimpleNamespace(size_m=s, half_m=s / 2)
        shifted = dataclasses.replace(gmap, y0=gmap.y0 - self.cy)
        self.imgs = [ground_image(shifted, win, -cx, px_per_m=PX_PER_M, seed=seed + k)
                     for k, cx in enumerate(self.cxs)]  # fmt: skip

    def patch(self, x: float, y: float, rng=None) -> np.ndarray:
        k = int(np.clip((x - self.x_lo) // JOB_WIN_M, 0, len(self.cxs) - 1))
        img, n = self.imgs[k], self.imgs[k].shape[0]
        half = int(PATCH_M * PX_PER_M / 2)
        c = int((x - self.cxs[k] + JOB_WIN_M / 2) * PX_PER_M)
        r = int((y - self.cy + JOB_WIN_M / 2) * PX_PER_M)
        r0, c0 = np.clip(r - half, 0, n - 2 * half), np.clip(c - half, 0, n - 2 * half)
        return self._finish(img[r0 : r0 + 2 * half, c0 : c0 + 2 * half], rng)


class JobWalk(FieldWalk):
    """``FieldWalk`` on job A over the Quincy lidar: the ground blobs of ``job_map(seed)``
    painted along the route. The planner adds the slope price of the site route planner
    (``pace.play.illustrative_risk``, a stand-in curve) to the ground's cost; the ground-blind
    walk ("straight") follows the slope-only least-cost route. The ground planner works inside
    a band of ``JOB_BAND_M`` around that route: the site planner picks the corridor from the
    lidar slopes, the ground scan picks the footing inside it."""

    y_range = JOB_Y

    def _world(self, seed: int, cell_m: float, picture: bool):
        from pace.sim.go1 import START_MARGIN_M
        from pace.sim.ground import ground_image

        tile, xy = job_a()
        self.goal_x = float(xy[-1, 0])
        self.gmap = job_map(seed)  # 0.25 m at any cell_m: films walk exactly like trials
        self.pic = JobPicture(self.gmap, seed) if self.nav.know != "straight" else None
        floor = None
        if picture:
            floor = ground_image(self.gmap, tile, -tile.half_m + START_MARGIN_M,
                                 px_per_m=JOB_FLOOR_PX_PER_M, seed=seed)  # fmt: skip
        return self.gmap, tile, floor

    def _avoid_cost(self) -> np.ndarray:
        from pace.sim.ground import KINDS

        return np.array([JOB_AVOID_S * (k in JOB_AVOID) for k in KINDS])

    def _extra_cost(self, plan_map) -> np.ndarray:
        from pace.play import ROUTE_CELL_M, illustrative_risk
        from pace.sim.go1 import start_x

        x, y = plan_map._xy()
        t = self.tile
        x = x + start_x(t, "west")
        h = ROUTE_CELL_M / 2
        gx = (t.height_at(x + h, y) - t.height_at(x - h, y)) / ROUTE_CELL_M
        gy = (t.height_at(x, y + h) - t.height_at(x, y - h)) / ROUTE_CELL_M
        deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        p = illustrative_risk(deg)
        cost = C_FALL_S * -np.log1p(-p) / ROUTE_CELL_M + JOB_STEEP_S * (deg > JOB_STEEP_DEG)
        from scipy.ndimage import distance_transform_edt

        _, xy = job_a()  # the site planner's route, densified onto the grid
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
        u = np.arange(0.0, s[-1], plan_map.cell_m / 2)
        px, py = np.interp(u, s, xy[:, 0]), np.interp(u, s, xy[:, 1])
        on = np.ones(plan_map.grid.shape, bool)
        r = ((py - plan_map.y0) / plan_map.cell_m).astype(int)
        c = ((px - plan_map.x0) / plan_map.cell_m).astype(int)
        ok = (r >= 0) & (r < on.shape[0]) & (c >= 0) & (c < on.shape[1])
        on[r[ok], c[ok]] = False
        off = distance_transform_edt(on) * plan_map.cell_m
        return cost + JOB_OFF_S * np.minimum(off, JOB_BAND_M) + JOB_BAND_S * (off > JOB_BAND_M)

    def _straight(self, x: float, y: float) -> np.ndarray:
        _, xy = job_a()
        return np.vstack([[x, y], xy[1:]])


def job_walk(job) -> dict:
    """Worker: ``job = (seed, nav, costs, classifier, adapt, max_s)`` on job A."""
    import torch

    torch.set_num_threads(1)
    seed, nav, costs, clf, adapt, max_s = job
    w = JobWalk(seed, nav, costs, clf, adapt, payload_kg=PAYLOAD_KG)
    route = w.route.copy()
    out = w.run(max_s)
    out["route"] = route.tolist()
    return out


# --- films ----------------------------------------------------------------------------------


class FieldPanel(FieldWalk):
    """``FieldWalk`` for ``pace.film``: the painted field, the route it is following now
    (orange), the ground it judges risky near it (red dots: over 10 s/m) and,
    in live modes, the patches the camera just classified (small white dots)."""

    def __init__(self, seed: int, nav: Nav, costs: dict, classifier: str, adapt: str,
                 payload_kg: float = 110.0):  # fmt: skip
        super().__init__(seed, nav, costs, classifier, adapt, payload_kg, cinematic=True,
                         picture=True, cell_m=0.1)  # fmt: skip
        env = self.env
        self.model, self.data = env.model, env.data
        self.track = env.trunk
        self.camera_m = 1.5 * float(env.CAMERA_M)
        self.ground_z = env.ground_z
        self.xy = np.array([[0.0, 0.0], [0.01, 0.0]])  # film's own route line: unused
        self.k = 0

    def step(self) -> None:
        super().step()
        self.k += 1

    @property
    def route_at_m(self) -> float:
        return max(0.0, float(self.data.qpos[0]))

    @property
    def route_m(self) -> float:
        return self.goal_x

    def draw_extra(self, scene) -> None:
        import mujoco

        from pace.ground import GroundPanel
        from pace.play import draw_route
        from pace.sim.look import _add

        GroundPanel.draw_extra(self, scene)  # puddle water, slipping feet, rolling stones
        z = lambda x, y: self.ground_z(x, y) + 0.06  # noqa: E731
        rest = self.route[self.follow.i :] if self.nav.know != "straight" else self.route
        if len(rest) > 1:
            pts = np.array([(x, y, z(x, y)) for x, y in rest[::2]])
            draw_route(scene, pts, rgba=(1.0, 0.55, 0.1, 0.9), width=0.03)
        if self.nav.know == "straight":
            return
        shape = self.know.kind.shape
        cx, cy = float(self.data.qpos[0]), float(self.data.qpos[1])
        s = float(self.env.scale)
        for x in np.arange(math.floor(cx) - 1, cx + 7, 1.0):
            for y in np.arange(math.floor(cy) - 4, cy + 4.5, 1.0):
                r, c = self.know.cell(x, y)
                if not (0 <= r < shape[0] and 0 <= c < shape[1]):
                    continue
                if self.know.votes[r, c].sum() == 0 and self.know.felt[r, c] == 0:
                    continue
                v = self.know.votes[r, c]  # most likely ground (not the expected cost, which a
                # small chance of a keep-out ground would raise everywhere)
                likely = self.know.cost_of[int(v.argmax())] if v.sum() > 0 else 0.0
                if max(likely, self.know.felt[r, c]) < 10.0:
                    continue
                rgba = (0.95, 0.15, 0.1, 0.7)
                _add(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.06 * s, 0.004, 0],
                     [x, y, z(x, y)], rgba)  # fmt: skip
        for x, y in self.seen[::2]:
            _add(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.025 * s] * 3, [x, y, z(x, y)],
                 (1.0, 1.0, 1.0, 0.8))  # fmt: skip

    def hud_rows(self) -> list[tuple[str, str, tuple]]:
        from pace.ground import GroundPanel

        rows = GroundPanel.hud_rows(self)
        rows.insert(0, ("navigation", self.nav.name.replace(" route", ""), (255, 255, 255)))
        if self.nav.know != "straight":
            x, y = float(self.data.qpos[0]), float(self.data.qpos[1])
            yaw = self.yaw()
            k = self.know.kind[self.know.cell(x + 2 * math.cos(yaw), y + 2 * math.sin(yaw))]
            from pace.sim.ground import GROUNDS, KINDS

            ahead = GROUNDS[KINDS[k]].label if k >= 0 else "not seen yet"
            rows.insert(1, ("2 m ahead", ahead, (255, 255, 255)))
        return rows

    def close(self) -> None:
        self.env.close()
