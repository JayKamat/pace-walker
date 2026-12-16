"""Terrain-aware walking (pace.ground_nav): terrain table, expected cost, planner."""

import numpy as np

from pace.ground_nav import Knowledge, plan, route_cost, terrain_table
from pace.sim.ground import KINDS, GroundMap


def _row(case, fell, dist, v=0.5):
    return {"mode": "m", "case": case, "fell": fell, "distance_m": dist, "speed_mps": v,
            "cot": 1.0}  # fmt: skip


def test_terrain_table_prices_falls_per_meter():
    rows = [_row("firm", False, 10.0, 0.7)] * 4 + [_row("ice", True, 2.0, 0.3)] * 4
    t = terrain_table(rows, "m", c_fall_s=100.0)
    assert t["ice"]["fall_rate"] == 1.0 and t["firm"]["fall_rate"] == 0.0
    assert np.isclose(t["ice"]["falls_per_m"], 4.5 / 8.0)
    assert t["ice"]["cost_s_per_m"] > 10 * t["firm"]["cost_s_per_m"]


def _field():
    g = GroundMap._blank(("firm", "ice"), length_m=20.0, width_m=10.0, x0=0.0)
    x, y = g._xy()
    g.grid[(x > 8) & (x < 12) & (np.abs(y) < 2.5)] = 1  # an ice block across the middle
    return g


def _costs():
    return {"firm": {"cost_s_per_m": 2.0}, "ice": {"cost_s_per_m": 70.0}}


def test_planner_walks_around_known_ice():
    g = _field()
    k = Knowledge(g, _costs())
    k.votes[g.grid == 1, KINDS.index("ice")] = 1.0
    k.votes[g.grid == 0, KINDS.index("firm")] = 1.0
    pts = plan(k.cost_grid(), g, (1.0, 0.0), 18.0, y_lim=4.5)
    on_ice = [g.grid[int((y - g.y0) / 0.25), int((x - g.x0) / 0.25)] == 1 for x, y in pts]
    assert not any(on_ice) and pts[-1][0] >= 17.5
    straight = np.linspace([1.0, 0.0], [18.0, 0.0], 50)
    assert route_cost(k.cost_grid(), g, pts) < route_cost(k.cost_grid(), g, straight)


def test_unsure_sightings_are_priced_by_expected_cost():
    g = _field()
    k = Knowledge(g, _costs())
    k.votes[0, 0, KINDS.index("firm")] = 0.5
    k.votes[0, 0, KINDS.index("ice")] = 0.5
    c = k.cost_grid(inflate=False)
    assert np.isclose(c[0, 0], 36.0)
    assert np.isclose(c[5, 5], k.unknown_cost)  # never seen
