"""Ground chaos in the Go1 scene (MuJoCo): firm ground changes nothing, ice slips, soil sinks."""

import numpy as np
import pytest

pytestmark = pytest.mark.sim
go1 = pytest.importorskip("pace.sim.go1")


def _walk(kind, load=0.0, steps=150, wrap=True):
    from pace.registry import ROBOTS
    from pace.sim.ground import GroundEnv, GroundMap

    env, _ = ROBOTS.get("go1")(load, visual=False, noise=False, command=(0.6, 0.0, 0.0))
    from pace.train.go1_policy import Go1Walker

    walker = Go1Walker(env, "pretrained")
    e = GroundEnv(env, GroundMap.uniform(kind, start_m=-50.0)) if wrap else env
    e.reset(seed=0)
    for _ in range(steps):
        e.step(walker.act())
    return env, e


def test_firm_ground_leaves_the_physics_unchanged():
    plain, _ = _walk("firm", wrap=False, steps=60)
    wrapped, _ = _walk("firm", steps=60)
    assert np.allclose(plain.data.qpos, wrapped.data.qpos, atol=1e-6)


def test_ice_slips_more_than_firm_ground():
    _, firm = _walk("firm")
    _, ice = _walk("ice")
    assert ice.stats()["slip_per_stance_s"] > 1.5 * firm.stats()["slip_per_stance_s"]


def test_a_heavier_load_sinks_deeper_in_mud():
    _, light = _walk("mud", 0.0)
    _, heavy = _walk("mud", 0.4)
    assert heavy.sink_target["mud"] > light.sink_target["mud"]
    assert heavy.stats()["sink_mean_cm"] > light.stats()["sink_mean_cm"] > 0.0


def test_reset_takes_back_the_ground_forces():
    env, e = _walk("mud", 0.4, steps=80)
    assert np.any(env.data.qfrc_applied)
    e.reset(seed=1)
    assert np.allclose(env.data.qfrc_applied, 0.0)
