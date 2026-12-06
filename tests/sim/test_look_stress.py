"""Cinematic look changes only the picture; stresses change the walk as intended."""

import numpy as np
import pytest

from pace.sim.stress import Stress, StressedEnv, stress_ladder

pytestmark = pytest.mark.sim
go1 = pytest.importorskip("pace.sim.go1")


def _walk(env, n=60):
    env.reset(seed=1)
    for _ in range(n):
        env.step(np.zeros(env.model.nu))
    return env.data.qpos.copy()


def test_cinematic_look_keeps_the_physics():
    from pace.registry import ROBOTS

    plain, _ = ROBOTS.get("go1")(0.2, visual=True)
    nice, _ = ROBOTS.get("go1")(0.2, visual=True, cinematic=True)
    assert nice.model.nlight >= 2
    np.testing.assert_allclose(_walk(plain), _walk(nice), atol=1e-9)


def test_balance_state_of_a_standing_robot_is_inside_its_feet():
    from pace.registry import ROBOTS
    from pace.sim.balance import measure

    env, _ = ROBOTS.get("go1")(0.0, visual=False)
    env.reset(seed=0)
    for _ in range(25):
        env.step(np.zeros(env.model.nu))
    b = measure(env)
    assert b.com_margin_m > 0.02
    assert b.contact.sum() >= 3
    assert b.tilt_deg < 10


def test_stresses_apply_and_push_moves_the_robot():
    from pace.registry import ROBOTS

    env, _ = ROBOTS.get("go1")(0.2, visual=False)
    s = StressedEnv(
        env,
        Stress(
            "t",
            motor_frac=0.5,
            friction=0.3,
            noise_x=3.0,
            lag_steps=2,
            load_shift_m=(0.05, 0.0, 0.0),
        ),
    )
    s.reset(seed=0)
    assert env.model.geom_friction[env.floor, 0] == pytest.approx(0.3)
    assert env.noise == pytest.approx(3.0)
    assert env.model.actuator_gainprm[0, 0] == pytest.approx(0.5 * go1.KP)
    calm, _ = ROBOTS.get("go1")(0.2, visual=False)
    pushed = StressedEnv(calm, Stress("p", push_mps=1.0, push_every_s=0.1))
    pushed.reset(seed=0)
    for _ in range(10):
        pushed.step(np.zeros(calm.model.nu))
    assert pushed.pushes >= 1
    assert np.linalg.norm(calm.data.qvel[:2]) > 0.2


def test_ladder_has_every_kind():
    kinds = {s.tags.get("kind", "none") for s in stress_ladder()}
    assert kinds == {
        "none",
        "push",
        "noise",
        "lag",
        "motors",
        "friction",
        "load_fwd",
        "load_side",
        "combined",
    }


def test_training_env_draws_a_stress_each_episode_and_pays_for_balance():
    pytest.importorskip("torch")
    from pace.train.go1_ppo import make_env

    spec = dict(
        robot="go1",
        stress={"p_on": 1.0, "lag_steps": [1, 1]},
        balance_weight=5.0,
        random_yaw=False,
        seed=3,
    )
    env = make_env(spec)
    assert isinstance(env, StressedEnv)
    env.reset(seed=3)
    first = env.stress
    assert first.lag_steps == 1 and first.push_mps > 0 and first.friction is not None
    _, _, _, _, info = env.step(np.zeros(12))
    assert "reward_capture_margin" in info
    env.reset()
    assert env.stress != first


def test_sensor_view_is_one_lattice_with_the_inputs_inside_and_ghosts_behind():
    import mujoco

    from pace.registry import ROBOTS
    from pace.sim.go1 import SCAN_X, SCAN_Y
    from pace.sim.look import SensorOverlay

    env, _ = ROBOTS.get("go1")(0.0, visual=True, cinematic=True, height_scan=True)
    env.reset(seed=0)
    view = SensorOverlay(float(env.scale), ghosts=3)
    scene = mujoco.MjvScene(env.model, maxgeom=6000)
    for _ in range(40):  # 8 scan refreshes
        env.step(np.zeros(env.model.nu))
        scene.ngeom = 0
        view.draw(scene, env)
    assert len(view.ghosts) == 4  # 3 ghosts + the current scan
    # the inputs sit exactly on the lattice, and the lattice keeps the scan spacing around them
    r, c = view.iy0, view.ix0
    inner = view.lattice[r : r + SCAN_Y.size, c : c + SCAN_X.size]
    np.testing.assert_allclose(inner.reshape(-1, 3), env.scan_world)
    step = np.linalg.norm(view.lattice[0, 1, :2] - view.lattice[0, 0, :2])
    assert step == pytest.approx((SCAN_X[1] - SCAN_X[0]) * env.scale, rel=1e-6)
    assert view.lattice.shape[0] * view.lattice.shape[1] > 4 * SCAN_X.size * SCAN_Y.size
    assert scene.ngeom > 300  # nodes and links
