"""Chaos obstacles in the Go1 scene: slots, the lidar, contacts (MuJoCo)."""

import numpy as np
import pytest

pytestmark = pytest.mark.sim
go1 = pytest.importorskip("pace.sim.go1")


def _env():
    from pace.registry import ROBOTS

    env, _ = ROBOTS.get("go1")(0.0, visual=False, chaos=True, rest_start=True)
    env.reset(seed=0)
    return env


def test_chaos_slots_leave_the_robot_unchanged():
    from pace.registry import ROBOTS

    plain, _ = ROBOTS.get("go1")(0.0, visual=False)
    env = _env()
    from pace.sim.chaos import KIND, KINDS, LIMBS

    slots = sum(len(k.sizes) for k in KINDS)
    assert env.model.nmocap == slots + len(LIMBS) * len(KIND["walker"].sizes)
    assert np.isclose(plain.model.body_mass.sum(), env.model.body_mass.sum())


def test_lidar_sees_an_obstacle_and_not_the_ground():
    import mujoco

    from pace.sim.chaos import ObstacleLidar

    env = _env()
    lidar = ObstacleLidar(env.model, env.data, env.trunk, 1.0, np.random.default_rng(0))
    assert len(lidar.scan()) == 0  # only the ground around: nothing
    mid = env.model.body("chaos_boulder_0").mocapid[0]
    env.data.mocap_pos[mid] = [2.0, 0.0, 0.3]
    mujoco.mj_forward(env.model, env.data)
    pts = lidar.scan()
    assert len(pts) > 3
    assert np.all(np.abs(np.linalg.norm(pts[:, :2] - [2.0, 0.0], axis=1)) < 0.5)


def test_field_spawns_ahead_and_counts_a_hit():
    import mujoco

    from pace.sim.chaos import ChaosField, Event

    env = _env()
    route = np.array([[0.0, 0.0], [20.0, 0.0]])
    ev = [Event(0, "boulder", 4.0, 1.0, 0.0, 0.0)]
    field = ChaosField(env.model, env.data, route, env.ground_z, ev, env.dt)
    field.step(0.0, 0.0)
    assert ev[0].slot >= 0 and np.allclose(ev[0].pos, [4.0, 0.0])
    mid = env.model.body("chaos_boulder_0").mocapid[0]
    env.data.mocap_pos[mid] = env.data.qpos[:3] + [0.25, 0.0, -0.1]  # into the robot
    mujoco.mj_forward(env.model, env.data)
    field.step(0.0, 0.1)
    assert ev[0].hit
