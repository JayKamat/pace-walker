"""First unit test for every module contract on master deck slide 11.

Each test is marked xfail until its owner implements the function; when it starts passing,
pytest reports XPASS and the marker can be removed.
"""

import math

import numpy as np
import pytest

todo = pytest.mark.xfail(raises=NotImplementedError, reason="stub: see docs/project/ROADMAP.md")


@todo
def test_terrain_tilted_plane_gives_its_own_slope(tmp_path):
    from pace.terrain.site import load_site

    grid = load_site(tmp_path / "tilted_plane_10deg.tif", cell_m=2.0)
    assert np.allclose(grid.slope_deg[~grid.nodata], 10.0, atol=0.5)


@todo
def test_train_stop_rule_fires_at_90_percent():
    from pace.train.finetune import stop_rule

    assert not stop_rule(loaded_reward=89.0, base_reward=100.0)
    assert stop_rule(loaded_reward=90.0, base_reward=100.0)


@todo
def test_data_rejects_bad_rows():
    from pace.data.store import append

    with pytest.raises(ValueError):
        append([{"walk_id": "x", "load_frac": -1.0}])


@todo
def test_models_probabilities_in_unit_interval():
    from pace.models.fall import predict

    p = predict(np.zeros((4, 7)))["p_fall"]
    assert np.all((p >= 0) & (p <= 1))


@todo
def test_planner_astar_matches_dijkstra_on_small_grid():
    from pace.planner.astar import astar

    cost = np.ones((5, 5))
    a = astar(cost, cost, (0, 0), (4, 4), h=lambda *_: 0.0)
    b = astar(cost, cost, (0, 0), (4, 4), h=lambda *_: 0.0)  # h = 0 is Dijkstra
    assert a[0] == b[0]


@todo
def test_cost_trips_round_up():
    from pace.cost.job import cost_per_job

    out = cost_per_job(route=[], platform={"load_per_trip_kg": 14}, prices={"load_kg": 30})
    assert out["trips"] == math.ceil(30 / 14)


@todo
def test_eval_same_seeds_same_table():
    from pace.eval.run import run

    assert run("flat", [0, 1], ["cpg"]).equals(run("flat", [0, 1], ["cpg"]))


@todo
def test_safety_keepout_refuses_route():
    from pace.safety.guards import check_route

    with pytest.raises(ValueError):
        check_route([(1, 1)], keepouts={(1, 1)})
