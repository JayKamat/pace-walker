"""Parallel runs must give exactly the same results as serial runs with the same seeds."""

import pytest

pytestmark = pytest.mark.sim


def test_walk_grid_parallel_equals_serial():
    from pace.sim.rollout import walk_grid

    args = (["slow", "fast"], [0.0, 0.4], [0, 1], 30)
    assert walk_grid(*args, workers=1) == walk_grid(*args, workers=2)


def test_gait_grid_parallel_equals_serial_including_step_log():
    from pace.gait.cpg_check import run_grid

    log1, log2 = [], []
    a = run_grid(["medium"], [0.0, 0.2], [0, 1], 20, step_log=log1, workers=1)
    b = run_grid(["medium"], [0.0, 0.2], [0, 1], 20, step_log=log2, workers=2)
    assert a == b and log1 == log2 and len(log1) == 4 * 20
