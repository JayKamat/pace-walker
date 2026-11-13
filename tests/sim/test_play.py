import math

import pytest

from pace.core.geometry import wrap_angle


@pytest.mark.sim
def test_steering_scales_hip_strides():
    from pace.play import PlaySession

    s = PlaySession("medium")
    c = s.ctrl
    straight = c.desired_qpos(0.7)
    c.s = 0.3
    turned = c.desired_qpos(0.7)
    from src.controllers.cpg_controller_leaper import J2IDX  # on sys.path after setup

    assert turned[J2IDX["fl_hip"]] == pytest.approx(straight[J2IDX["fl_hip"]] * 0.7)
    assert turned[J2IDX["fr_hip"]] == pytest.approx(straight[J2IDX["fr_hip"]] * 1.3)
    assert turned[J2IDX["fl_knee"]] == pytest.approx(straight[J2IDX["fl_knee"]])
    s.close()


@pytest.mark.sim
def test_session_turns_to_target_and_handles_keys():
    from pace.play import PlaySession, torso_yaw

    s = PlaySession("medium", seed=0)
    for _ in range(3):
        s.handle("turn_left")  # target +90 deg from start
    for _ in range(300):
        s.step()
    assert s.falls == 0
    assert abs(wrap_angle(torso_yaw(s.data) - s.target_yaw)) < math.radians(20)

    mass0 = float(s.model.body_mass[1])
    s.handle("payload")
    assert s.payload_frac == 0.2 and s.model.body_mass[1] > mass0
    s.handle("faster")
    assert s.preset == "fast" and s.ctrl.freq == s.ctrl.PRESETS["fast"]["freq"]
    s.handle("leg_loss")
    s.step()
    assert s.data.ctrl[0:3].tolist() == [0.0, 0.0, 0.0]
    s.handle("pause")
    t = float(s.data.time)
    s.step()
    assert float(s.data.time) == t
    s.close()


@pytest.mark.sim
def test_session_walks_the_scaled_robot_on_a_height_grid():
    import numpy as np

    from pace.play import PlaySession
    from pace.sim.heightfield import grid_patch

    z = np.zeros((20, 20)) + 0.02 * np.arange(20)[None, :]  # gentle rise to the east
    s = PlaySession("medium", robot="leaper_phys", terrain=grid_patch(z, 1.0, 0, 0, 15.0))
    assert s.body_mass == pytest.approx(15.0)
    for _ in range(100):
        s.step()
    assert s.falls == 0 and s.data.qpos[0] > 0.5
    s.close()


def test_session_rejects_unknown_robots():
    from pace.play import PlaySession

    with pytest.raises(ValueError):
        PlaySession(robot="spot")


def test_quincy_map_marks_the_patch(tmp_path, monkeypatch):
    import numpy as np

    import pace.play as play

    win = tmp_path / "win.npz"
    z = np.add.outer(np.arange(60.0), np.arange(60.0)) * 0.1
    np.savez(win, z=z, cell_m=1.0, west_m=1000.0, north_m=5000.0)
    monkeypatch.setattr(play, "fetch_quincy_window", lambda path=None: win)
    out = play.quincy_map(tmp_path / "m.png", (10, 20, 30), [{"row": 0, "col": 0, "falls": 2}])
    assert out.exists() and out.stat().st_size > 1000
    t = play.quincy_patch(10, 20, 30.0)
    assert t.site == "quincy" and t.size_m == pytest.approx(30.0)


def test_route_follower_aims_ahead_and_finishes():
    from pace.play import RouteFollower

    f = RouteFollower([(0, 0), (10, 0), (10, 10)])
    assert f.length_m == pytest.approx(20.0)
    assert f.target_yaw((0.0, 1.0)) == pytest.approx(
        math.atan2(-1.0, 10.0)
    )  # first point >= 3 m on
    assert f.target_yaw((10.0, 5.0)) == pytest.approx(math.pi / 2)
    assert f.progress == pytest.approx(0.5) and not f.done
    f.target_yaw((10.0, 9.5))
    assert f.done and f.progress == 1.0
    with pytest.raises(ValueError):
        RouteFollower([(0, 0)])


def test_grid_routes_detour_around_a_steep_ridge():
    import numpy as np

    from pace.play import grid_routes

    z = np.zeros((30, 40))
    z[5:30, 18:22] = 5.0  # a 5 m wall across the straight line, open in the north
    r = grid_routes(z, 2.0, (20, 2), (20, 37))
    assert r["shortest"]["length_m"] == pytest.approx(70.0)
    assert r["least_cost"]["length_m"] > r["shortest"]["length_m"]
    assert r["least_cost"]["p_fall"] < r["shortest"]["p_fall"]
    assert r["least_cost"]["rc"][:, 0].min() < 5  # went round the north end


@pytest.mark.sim
def test_session_follows_a_route_and_counts_stalls():
    import numpy as np

    from pace.play import PlaySession
    from pace.sim.heightfield import grid_patch

    route = [(0.0, 0.0), (4.0, 0.0), (6.0, 2.0)]
    flat = grid_patch(np.zeros((20, 20)), 1.0, 0, 0, 15.0)
    s = PlaySession("medium", robot="leaper_phys", terrain=flat, route=route)
    for _ in range(1200):
        s.step()
    assert s.route.done and s.falls == 0 and s.stalls == 0
    s.close()


def test_balance_reflex_shortens_front_legs_only_when_the_nose_rises():
    import numpy as np

    from pace.play import BALANCE_KNEE_RAD, FRONT_KNEES, balance_offsets, nose_up

    def pitched(deg):  # rotation about +y: positive = nose down
        a = math.radians(deg) / 2
        return (math.cos(a), 0.0, math.sin(a), 0.0)

    assert nose_up(pitched(10)) == pytest.approx(-math.sin(math.radians(10)))
    assert not balance_offsets(pitched(6)).any()  # nose a little down, as in the trot: off
    q = balance_offsets(pitched(-20))  # nose 20 deg up: full reflex
    assert q[list(FRONT_KNEES)] == pytest.approx(-BALANCE_KNEE_RAD)
    assert not np.delete(q, FRONT_KNEES).any()
    mid = balance_offsets(pitched(-1))
    assert -BALANCE_KNEE_RAD < mid[1] < 0


@pytest.mark.sim
def test_session_balance_toggles_and_still_trots_on_flat_ground():
    from pace.play import PlaySession

    s = PlaySession("medium", robot="leaper_phys", balance=True)
    assert s.ctrl.balance and "ON" in s.status()[1]
    for _ in range(200):
        s.step()
    assert s.falls == 0 and s.data.qpos[0] > 1.0
    s.handle("balance")
    assert not s.ctrl.balance
    s.close()


def test_gait_bands_and_slope_ahead():
    from pace.play import GAIT_BANDS, TerrainGait, gait_band

    assert [gait_band(v) for v in (-10, -4, 0, 4, 10)] == [
        "down_steep", "down_mild", "flat", "up_mild", "up_steep",
    ]  # fmt: skip
    g = TerrainGait(lambda x, y: 0.1 * x)  # ground rising 0.1 m per m to the east

    assert g.slope_ahead((0.0, 0.0), 0.0) == pytest.approx(math.degrees(math.atan(0.1)))
    assert g.slope_ahead((0.0, 0.0), math.pi) == pytest.approx(-math.degrees(math.atan(0.1)))

    class Ctrl:
        def set_gait(self, gait):
            self.gait = gait

    c = Ctrl()
    assert g.update(c, (0.0, 0.0), 0.0, 0.05) == "flat"  # must hold before switching
    for _ in range(10):
        band = g.update(c, (0.0, 0.0), 0.0, 0.05)
    assert band == "up_mild" and c.gait is GAIT_BANDS["up_mild"]


@pytest.mark.sim
def test_follow_route_returns_one_result_row(monkeypatch):
    import numpy as np

    import pace.play as play
    from pace.sim.heightfield import grid_patch

    def tiny_job(job, route):
        tile = grid_patch(np.zeros((30, 30)), 1.0, 0, 0, 20.0, site="quincy")
        return tile, np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), {"p_fall": 0.01}

    monkeypatch.setattr(play, "quincy_job", tiny_job)
    row = play.follow_route("A", "least_cost", 0.2, 0, "terrain_gait", max_steps=600)
    assert row["route"] == "least_cost" and row["gait"] == "terrain_gait"
    assert row["load_frac"] == 0.2 and row["route_m"] == 2.0 and row["time_min"] <= 0.5
    assert 0.0 <= row["unaided_frac"] <= 1.0 and row["falls"] >= 0
    rows = play.route_grid("A", ["least_cost"], ["stock"], [0.0], [0], max_steps=5)
    assert len(rows) == 1 and not rows[0]["reached"]
    with pytest.raises(ValueError):
        play.follow_route(gait="moonwalk")
