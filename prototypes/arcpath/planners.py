"""Grid search planners: the Theme 4 core.

All planners run the same 8-connected best-first search over a per-cell cost
grid (seconds per meter). They differ only in what the cost means and how
much the heuristic is trusted:

    distance   every walkable cell costs the same  (engine navmesh baseline)
    time       learned seconds per meter
    risk       learned seconds per meter + lambda * learned failure hazard per meter
    weight     heuristic multiplier: 0 = Dijkstra, 1 = A*, >1 = weighted A* (faster, bounded-suboptimal)
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass

import numpy as np

from .costmodel import TraversabilityModel
from .terrain import TerrainMap

MOVES = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
SQRT2 = math.sqrt(2)


@dataclass
class PlanResult:
    path: list            # grid cells (row, col), start to goal
    cost: float           # sum of cell costs along the path, in the planner's own units
    expansions: int       # nodes popped from the open list
    ms: float             # planning wall time
    found: bool


def octile(a, b):
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (dr + dc) + (SQRT2 - 2) * min(dr, dc)


def grid_search(cost: np.ndarray, start, goal, cell: float, weight: float = 1.0) -> PlanResult:
    """Best-first search on a cost-per-meter grid. weight=0 Dijkstra, 1 A*, >1 weighted A*.

    The heuristic octile_distance * min(cost) is admissible, so weight <= 1 returns an
    optimal path and weight w returns a path costing at most w times the optimum.
    """
    t0 = time.perf_counter()
    rows, cols = cost.shape
    hmin = float(np.min(cost)) * cell * weight
    g = {start: 0.0}
    parent = {start: None}
    closed = set()
    tie = 0
    open_ = [(hmin * octile(start, goal), tie, start)]
    expansions = 0
    while open_:
        _, _, node = heapq.heappop(open_)
        if node in closed:
            continue
        closed.add(node)
        expansions += 1
        if node == goal:
            break
        r, c = node
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or (nr, nc) in closed:
                continue
            step = (SQRT2 if dr and dc else 1.0) * cell * 0.5 * (cost[r, c] + cost[nr, nc])
            if not math.isfinite(step):
                continue
            ng = g[node] + step
            if ng < g.get((nr, nc), math.inf):
                g[(nr, nc)] = ng
                parent[(nr, nc)] = node
                tie += 1
                heapq.heappush(open_, (ng + hmin * octile((nr, nc), goal), tie, (nr, nc)))
    ms = (time.perf_counter() - t0) * 1000
    if goal not in parent:
        return PlanResult([], math.inf, expansions, ms, False)
    path, n = [], goal
    while n is not None:
        path.append(n)
        n = parent[n]
    return PlanResult(path[::-1], g[goal], expansions, ms, True)


def cost_grids(tmap: TerrainMap, model: TraversabilityModel, margin: float = 0.6):
    """Per-cell seconds-per-meter and failure-hazard-per-meter grids, regions inflated by the robot's size."""
    flat = model.sec_per_m_flat
    sec = tmap.region_grid(lambda r: model.sec_per_m(r.kind, r.param), margin, base=flat)
    haz = tmap.region_grid(lambda r: model.hazard_per_m(r.kind, r.param), margin, base=0.0)
    return sec, haz


PLANNERS = {
    # name: (cost recipe, heuristic weight)
    "distance A* (baseline)": ("distance", 1.0),
    "time A*": ("time", 1.0),
    "risk Dijkstra": ("risk", 0.0),
    "risk A*": ("risk", 1.0),
    "risk weighted A* (w=2)": ("risk", 2.0),
}


def plan(tmap: TerrainMap, model: TraversabilityModel, planner: str, risk_weight: float = 60.0) -> dict:
    """Plan start->goal with a named planner. risk_weight = seconds of detour worth one nat of failure risk."""
    recipe, weight = PLANNERS[planner]
    sec, haz = cost_grids(tmap, model)
    if recipe == "distance":
        cost = np.full(sec.shape, model.sec_per_m_flat)
    elif recipe == "time":
        cost = sec
    else:
        cost = sec + risk_weight * haz
    res = grid_search(cost, tmap.to_cell(*tmap.start), tmap.to_cell(*tmap.goal), tmap.cell, weight)
    xy = [tmap.to_xy(rc) for rc in res.path]
    # what the learned model predicts for this path (the same yardstick for every planner)
    seg = [(math.dist(a, b), rc) for a, b, rc in zip(xy, xy[1:], res.path[1:])]
    pred_time = sum(d * sec[rc] for d, rc in seg)
    pred_success = math.exp(-sum(d * haz[rc] for d, rc in seg))
    return dict(planner=planner, found=res.found, expansions=res.expansions, plan_ms=round(res.ms, 2),
                path_m=round(sum(d for d, _ in seg), 2), pred_time_s=round(pred_time, 1),
                pred_success=round(pred_success, 3), waypoints=[(round(x, 2), round(y, 2)) for x, y in xy])
