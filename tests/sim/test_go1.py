"""Go1 robot, the pretrained Playground policy and the PPO fine-tune plumbing."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")  # the sim extra; CI's unit job runs without it

from pace.sim.go1 import EXTERNAL, GO1_TASK  # noqa: E402

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(
        not (EXTERNAL / "mujoco_playground" / GO1_TASK).exists(),
        reason="Go1 assets not downloaded (pace.sim.go1.fetch_go1_assets)",
    ),
]


def test_payload_adds_its_mass_and_can_change_per_episode():
    from pace.sim.go1 import Go1Env

    base = Go1Env()
    loaded = Go1Env(payload_frac=0.4)
    assert loaded.model.body_mass.sum() == pytest.approx(1.4 * base.model.body_mass.sum())
    assert loaded.robot_kg == pytest.approx(base.robot_kg)
    ranged = Go1Env(payload_range=(0.0, 0.4))
    seen = set()
    for s in range(5):
        ranged.reset(seed=s)
        seen.add(round(ranged.payload_frac, 3))
        assert ranged.model.body_mass[ranged.payload_id] == pytest.approx(
            ranged.payload_frac * ranged.robot_kg
        )
    assert len(seen) == 5 and all(0 <= x <= 0.4 for x in seen)


def test_pretrained_policy_walks_forward_through_the_walk_path():
    from pace.registry import ROBOTS, WALKERS
    from pace.sim.episode import run_episode

    env, info = ROBOTS.get("go1")(0.2, command=(0.8, 0.0, 0.0))
    try:
        assert info.payload_kg == pytest.approx(0.2 * info.total_mass_kg)
        res = run_episode(env, WALKERS.get("go1_ppo")(env, "pretrained"), 0, 250)
    finally:
        env.close()
    assert not res.fell and res.distance_m > 3.0  # 0.8 m/s for 5 s
    assert res.energy_J > 0


def test_robot_starts_on_terrain():
    from pace.sim.go1 import Go1Env
    from pace.sim.heightfield import synth_tile

    tile = synth_tile(slope_deg=8.0, size_m=10.0)
    env = Go1Env(terrain=tile, noise=False, random_yaw=False)
    env.reset(seed=0)
    feet = env.data.site_xpos[env.feet_sites]
    gaps = [z - env.ground_z(x, y) for x, y, z in feet]
    assert all(-0.01 < g < 0.15 for g in gaps), gaps  # level spawn: downhill feet hang a little


def test_actor_round_trips_through_rsl_rl_layers():
    import torch
    from rsl_rl.modules import MLP

    from pace.train.go1_policy import load_actor
    from pace.train.go1_ppo import load_pretrained_into

    pre = load_actor("pretrained")

    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MLP(48, 12, [512, 256, 128], "swish")

    holder = Holder()
    load_pretrained_into(holder, pre)
    x = torch.randn(4, 48)
    xn = (x - pre.obs_mean) * pre.obs_inv_std
    assert torch.allclose(holder.mlp(xn), pre.forward(x)[:, :12], atol=1e-5)


def test_export_writes_a_loadable_walker(tmp_path):
    import torch
    from rsl_rl.modules import MLP

    from pace.train.go1_policy import load_actor
    from pace.train.go1_ppo import export_actor, load_pretrained_into

    pre = load_actor("pretrained")

    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MLP(48, 12, [512, 256, 128], "swish")

    holder = Holder()
    load_pretrained_into(holder, pre)
    path = export_actor(holder, pre, tmp_path / "go1.pt", iteration=0)
    again = load_actor(str(path))
    x = torch.randn(3, 48)
    assert torch.allclose(again.act(x), pre.act(x), atol=1e-6)


def test_route_task_starts_on_the_route_and_steers_along_it(tmp_path):
    from pace.sim.go1 import Go1Env
    from pace.sim.heightfield import synth_tile
    from pace.train.go1_ppo import RouteTask, load_routes, save_routes

    tile = synth_tile(slope_deg=0.0, size_m=20.0)
    route = np.array([(0.0, 0.0), (8.0, 0.0), (8.0, 6.0)])
    path = save_routes(tmp_path / "r.npz", tile, {"a": route})
    tile2, routes = load_routes(path)
    assert tile2.z.shape == tile.z.shape and np.allclose(routes[0], route)
    env = Go1Env(terrain=tile2, noise=False, random_yaw=False)
    env.reset(seed=0)
    task = RouteTask(env, routes, np.random.default_rng(0))
    task.reset()
    on_route = np.min(np.abs(env.data.qpos[1] - 0.0)) < 1e-6 or abs(env.data.qpos[0] - 8.0) < 1e-6
    assert on_route
    done = task.steer()
    assert not done and env.command[0] > 0  # walks forward along the route


def test_anymal_stands_with_payload_and_reads_its_own_sensors():
    from pace.registry import ROBOTS

    env, info = ROBOTS.get("anymal_c")(0.2)
    try:
        assert info.total_mass_kg == pytest.approx(45.0, abs=0.5)
        assert env.model.body_mass.sum() == pytest.approx(1.2 * info.total_mass_kg, rel=1e-3)
        obs, _ = env.reset(seed=0)
        assert obs.shape == (48,)
        for _ in range(50):
            obs, _, term, _, _ = env.step(np.zeros(12))
        assert not term and env.upright() > 0.95 and env.contacts().all()
        assert np.allclose(env.gravity(), [0, 0, -1], atol=0.1)
    finally:
        env.close()


def test_scaled_go1_follows_the_scaling_rules():
    from pace.sim.go1 import Go1Env

    base, big = Go1Env(visual=False), Go1Env(visual=False, scale=1.6)
    assert big.robot_kg == pytest.approx(base.robot_kg * 1.6**3, rel=1e-3)
    assert big.model.actuator_forcerange[2, 1] == pytest.approx(
        base.model.actuator_forcerange[2, 1] * 1.6**4, rel=1e-3
    )
    assert big.home[2] == pytest.approx(base.home[2] * 1.6)
    big.reset(seed=0)
    for _ in range(50):
        _, _, term, _, _ = big.step(np.zeros(12))
    assert not term and big.upright() > 0.95


def test_go1_route_seeds_differ_only_with_sensor_noise(monkeypatch):
    import pace.play as play
    from pace.sim.heightfield import grid_patch

    def tiny_job(job, route):
        tile = grid_patch(np.zeros((40, 40)), 1.0, 0, 0, 30.0, site="quincy")
        return tile, np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]), {"p_fall": 0.01}

    monkeypatch.setattr(play, "quincy_job", tiny_job)

    def walked(seed, noise, speed=None):
        return play.follow_route_go1(
            "A", "least_cost", 0.1, seed, max_steps=150, noise=noise, speed=speed
        )

    quiet = [walked(s, False)["energy_j"] for s in (0, 1)]  # energy: finer than walked_m
    noisy = [walked(s, True)["energy_j"] for s in (0, 1)]
    assert quiet[0] == quiet[1]  # no noise: the run is deterministic, seeds are copies
    assert noisy[0] != noisy[1]  # sensor noise drawn from the seed: real repeats
    row = walked(0, True, speed=0.4)
    assert row["speed_mps"] == 0.4 and row["noise"] and row["events"] == []
    assert row["walked_m"] < walked(0, True)["walked_m"]
    assert row["energy_j"] > 0 and row["peak_rms_nm"] == 0.0  # stock Go1 has no heat model


def test_go1_route_takes_route_points_and_robot_what_ifs(monkeypatch):
    import pace.play as play
    from pace.sim.heightfield import grid_patch

    def tiny_job(job, route):
        tile = grid_patch(np.zeros((40, 40)), 1.0, 0, 0, 30.0, site="quincy")
        return tile, np.array([[0.0, 0.0], [20.0, 0.0]]), {"p_fall": 0.01}

    monkeypatch.setattr(play, "quincy_job", tiny_job)
    xy = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]])
    row = play.follow_route_go1(
        "A",
        "least_cost",
        0.3,
        0,
        max_steps=100,
        robot="go1_hl",
        xy=xy,
        robot_kwargs={"motor_rated_nm": 174.0},
    )
    assert row["route_m"] == 10.0 and np.isnan(row["plan_p_fall"])
    assert row["peak_rms_nm"] > 0 and row["energy_j"] > 0


def test_go1_route_calls_on_step_every_control_step(monkeypatch):
    import pace.play as play
    from pace.sim.heightfield import grid_patch

    def tiny_job(job, route):
        tile = grid_patch(np.zeros((40, 40)), 1.0, 0, 0, 30.0, site="quincy")
        return tile, np.array([[0.0, 0.0], [20.0, 0.0]]), {"p_fall": 0.01}

    class Counter:
        n = 0

        def __call__(self, env):
            self.n += 1
            assert env.data.actuator_force.shape == (12,)

        def result(self):
            return self.n

    monkeypatch.setattr(play, "quincy_job", tiny_job)
    row = play.follow_route_go1("A", "least_cost", 0.0, 0, max_steps=40, on_step=Counter())
    assert row["on_step"] == 40
    assert "on_step" not in play.follow_route_go1("A", "least_cost", 0.0, 0, max_steps=5)


def test_fall_upright_ends_episodes_at_the_route_run_tilt():
    from pace.sim.go1 import FALL_UPRIGHT, Go1Env

    def tipped(env):
        env.reset(seed=0)
        env.data.qpos[3:7] = [np.cos(0.6), np.sin(0.6), 0.0, 0.0]  # rolled ~69 deg
        import mujoco

        mujoco.mj_forward(env.model, env.data)
        return env.step(np.zeros(12))[2]

    assert not tipped(Go1Env(0.0, visual=False))  # default: only upside down ends it
    assert tipped(Go1Env(0.0, visual=False, fall_upright=FALL_UPRIGHT + 0.1))


def test_cooled_heavy_lift_robot_holds_more_continuous_torque():
    from pace.registry import ROBOTS

    hl, _ = ROBOTS.get("go1_hl")(0.5, visual=False)
    cool, _ = ROBOTS.get("go1_hl_cool")(0.5, visual=False)
    assert cool.motor_rated_nm == pytest.approx(1.2 * hl.motor_rated_nm, rel=0.01)
    assert cool.motor_peak_nm == hl.motor_peak_nm and cool.scale == hl.scale


def test_go1_scenes_use_full_contact_solver_effort():
    from pace.sim.go1 import SOLVER_ITERATIONS, Go1Env

    env = Go1Env(0.0, visual=False)
    assert env.model.opt.iterations == SOLVER_ITERATIONS >= 50  # not Playground's GPU setting of 1


def test_gyro_pod_stays_level_and_keeps_the_walker_interface():
    from pace.registry import ROBOTS

    env, _ = ROBOTS.get("go1_hl")(0.5, payload_layout="belly_gyro", visual=False)
    fixed, _ = ROBOTS.get("go1_hl")(0.5, payload_layout="belly", visual=False)
    env.reset(seed=0)
    assert env.observation().shape == (48,) and env.action_space.shape == (12,)
    assert env.model.nq == fixed.model.nq + 2  # the gimbal's roll and pitch joints
    env.data.qvel[3] = 4.0  # roll the trunk hard; the pod's motors hold it level
    for _ in range(3):
        env.step(np.zeros(12))
    pod_up = env.data.xmat[env.payload_id].reshape(3, 3)[2, 2]
    assert env.upright() < 0.99 and pod_up > env.upright()


def test_height_scan_sees_a_step_and_noise_blocks_some_points():
    from pace.sim.go1 import SCAN_N, SCAN_X, SCAN_Y, Go1Env
    from pace.sim.heightfield import HeightTile

    z = np.zeros((81, 81))
    z[:, 20:] = 0.2  # a 20 cm step 0.5 m ahead of the start (robot starts at column 15)
    tile = HeightTile("test", "step", z, 0.1)
    clean = Go1Env(0.0, terrain=tile, visual=False, height_scan=True, noise=False)
    obs, _ = clean.reset(seed=0)
    assert obs.shape == (48 + SCAN_N,)
    grid = obs[48:].reshape(SCAN_Y.size, SCAN_X.size)
    assert grid[:, 0].mean() == pytest.approx(0.0, abs=0.03)  # behind: level ground
    assert grid[:, -1].mean() < -0.15  # ahead: the ground is ~20 cm higher (trunk "lower")
    noisy = Go1Env(0.0, terrain=tile, visual=False, height_scan=True, noise=True)
    noisy.reset(seed=1)
    assert not np.allclose(noisy._scan, clean._scan)


def test_widened_actor_acts_like_the_original():
    import torch

    from pace.train.go1_policy import actor_class, widen_actor

    torch.manual_seed(0)
    base = actor_class()()
    wide = widen_actor(base, 35)
    obs = torch.randn(4, 48)
    extra = torch.randn(4, 35)
    assert torch.allclose(base.act(obs), wide.act(torch.cat([obs, extra], 1)), atol=1e-6)
