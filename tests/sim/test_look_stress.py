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


def test_lidar_cloud_hits_the_ground_near_the_robot_only():
    import mujoco

    from pace.registry import ROBOTS
    from pace.sim.look import LidarCloud

    env, _ = ROBOTS.get("go1")(0.0, visual=True, cinematic=True)
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.zeros(env.model.nu))
    cloud = LidarCloud(scale=float(env.scale), radius_m=1.2, noise_m=0.0)
    cloud.scan(env)
    head = cloud.mount(env)
    assert head[2] > env.data.xpos[env.trunk][2]  # on a mast above the trunk
    assert len(cloud.points) > 500
    v = cloud.points[:, :2] - head[:2]
    quarter = np.histogram(np.arctan2(v[:, 1], v[:, 0]), bins=4, range=(-np.pi, np.pi))[0]
    assert quarter.min() > 0.15 * len(cloud.points)  # sees all the way round
    assert np.all(np.linalg.norm(cloud.points - head, axis=1) <= 1.2 * env.scale + 0.05)
    assert np.all(cloud.points[:, 2] < head[2])  # every beam points down
    scene = mujoco.MjvScene(env.model, maxgeom=600)
    cloud.draw(scene, env)
    assert scene.ngeom <= scene.maxgeom - 50  # leaves room for the other markers


def test_sensor_view_keeps_ghost_scans_and_draws_a_network():
    import mujoco

    from pace.registry import ROBOTS
    from pace.sim.look import LidarNetwork, SensorOverlay

    env, _ = ROBOTS.get("go1")(0.0, visual=True, cinematic=True, height_scan=True)
    env.reset(seed=0)
    view, net = SensorOverlay(float(env.scale), ghosts=3), LidarNetwork(float(env.scale))
    scene = mujoco.MjvScene(env.model, maxgeom=4000)
    for _ in range(40):  # 8 scan refreshes
        env.step(np.zeros(env.model.nu))
        scene.ngeom = 0
        view.draw(scene, env)
    assert len(view.ghosts) == 4  # 3 ghosts + the current scan
    before = scene.ngeom
    net.draw(scene, env)
    assert scene.ngeom > before + 100  # nodes and links
