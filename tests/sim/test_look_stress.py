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


def test_sensor_view_mesh_drapes_the_ground_and_holds_the_inputs():
    import mujoco

    from pace.registry import ROBOTS
    from pace.sim.go1 import SCAN_X, SCAN_Y
    from pace.sim.look import SensorOverlay

    env, _ = ROBOTS.get("go1")(0.0, visual=True, cinematic=True, height_scan=True)
    env.reset(seed=0)
    view = SensorOverlay(float(env.scale), sub=2)
    scene = mujoco.MjvScene(env.model, maxgeom=8000)
    for _ in range(10):
        env.step(np.zeros(env.model.nu))
    view.draw(scene, env)
    M = view.mesh
    # every mesh node sits just above the true ground
    for p in M.reshape(-1, 3)[::17]:
        assert p[2] - env.ground_z(p[0], p[1]) == pytest.approx(view.lift, abs=1e-9)
    # the scan points lie on the mesh (same pose and spacing), every sub-th node
    k = view.sub
    on = M[view.iy0 : view.iy0 + SCAN_Y.size * k : k, view.ix0 : view.ix0 + SCAN_X.size * k : k]
    np.testing.assert_allclose(on[..., :2].reshape(-1, 2), env.scan_world[:, :2], atol=1e-9)
    assert scene.ngeom > 500
    # ideal view (default): white input nodes sit on the mesh; show_error moves them off it
    white = [
        g.pos.copy()
        for g in scene.geoms[: scene.ngeom]
        if g.size[0] == pytest.approx(0.009 * env.scale)
    ]
    assert white and all(any(np.allclose(w, p) for p in on.reshape(-1, 3)) for w in white)
