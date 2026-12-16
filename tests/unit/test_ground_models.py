"""Ground chaos models without MuJoCo: Bekker sinkage, Janosi shear, layouts, metrics."""

import math

import numpy as np

from pace.ground import Case, recovery_times, wilson
from pace.sim.ground import (
    CLAY,
    GROUNDS,
    MUD,
    SAND,
    GroundMap,
    GroundRanges,
    bekker_force,
    bekker_sinkage,
    janosi,
)

FOOT_R = 0.0434  # the heavy carrier's foot radius, m


def test_bekker_sinkage_inverts_the_force_and_grows_with_load():
    z1 = bekker_sinkage(400.0, FOOT_R, CLAY)
    z2 = bekker_sinkage(800.0, FOOT_R, CLAY)
    assert 0 < z1 < z2 <= CLAY.layer_m
    assert math.isclose(bekker_force(z1, FOOT_R, CLAY), 400.0, rel_tol=1e-3)


def test_bekker_sinkage_is_capped_by_the_soft_layer():
    assert bekker_sinkage(1e6, FOOT_R, MUD) == MUD.layer_m
    assert bekker_force(MUD.layer_m + 0.005, FOOT_R, MUD) > 1.9 * bekker_force(
        MUD.layer_m, FOOT_R, MUD
    )


def test_sand_sinks_deeper_than_clay_under_the_same_load():
    assert bekker_sinkage(500.0, FOOT_R, SAND) > bekker_sinkage(500.0, FOOT_R, CLAY)


def test_janosi_friction_ramps_up_with_shear_and_keeps_a_floor():
    assert janosi(0.5, 0.0, 0.02) == 0.5 * 0.15
    assert janosi(0.5, 0.02, 0.02) < janosi(0.5, 0.1, 0.02) < 0.5
    assert math.isclose(janosi(0.5, 1.0, 0.02), 0.5, rel_tol=1e-6)


def test_ground_table_is_physical():
    for g in GROUNDS.values():
        assert 0 < g.mu[0] <= g.mu[1] <= 1.0
        assert 0 <= g.roll_p < 1
    assert GROUNDS["ice"].mu[1] < GROUNDS["wet_rock"].mu[0] < GROUNDS["firm"].mu[0]


def test_layouts_put_the_right_ground_in_the_right_place():
    u = GroundMap.uniform("ice", start_m=1.0)
    assert u.kinds[u.at(0.0, 0.0)] == "firm" and u.kinds[u.at(5.0, 0.0)] == "ice"
    s = GroundMap.split("ice", "mud")
    assert s.kinds[s.at(5.0, 1.0)] == "ice" and s.kinds[s.at(5.0, -1.0)] == "mud"
    st = GroundMap.stripes(("ice", "firm"), band_m=1.0)
    assert {st.kinds[st.at(x, 0.0)] for x in (1.5, 2.5)} == {"ice", "firm"}
    c = GroundMap.course(("mud", "sand"), leg_m=2.0)
    assert c.kinds[c.at(2.0, 0.0)] == "mud" and c.kinds[c.at(4.0, 0.0)] == "sand"
    assert c.kinds[c.at(500.0, 0.0)] == "firm"  # outside the grid


def test_patchwork_mixes_grounds_and_is_seeded():
    a = GroundMap.patchwork(np.random.default_rng(3))
    b = GroundMap.patchwork(np.random.default_rng(3))
    assert np.array_equal(a.grid, b.grid)
    assert sum(v > 0 for v in a.shares().values()) >= 6


def test_ranges_draw_every_layout():
    rng = np.random.default_rng(0)
    names = {GroundRanges().draw(rng).tags.get("layout") for _ in range(60)}
    assert {"uniform", "patchwork", "split", "stripes"} <= names


def test_wilson_interval_brackets_the_rate():
    lo, hi = wilson(5, 20)
    assert lo < 0.25 < hi
    assert wilson(0, 20)[0] == 0.0 and wilson(20, 20)[1] == 1.0


def test_recovery_time_after_a_slowdown():
    t = np.arange(1, 501) * 0.02
    v = np.full(500, 0.8)
    v[200:250] = 0.2  # one second slow after an edge at step 200
    g = np.zeros(500, int)
    g[200:] = 1
    (r,) = recovery_times(t, v, g)
    assert 1.0 < r < 3.0


def test_cases_cover_surfaces_edges_and_slopes():
    from pace.ground import cases

    groups = {c.group for c in cases()}
    assert groups == {"surface", "edge", "slope"}
    assert isinstance(Case("x", "surface", "uniform", ("ice",)).ground_map(), GroundMap)
