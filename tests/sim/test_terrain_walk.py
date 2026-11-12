import numpy as np
import pytest

pytestmark = pytest.mark.sim


def test_scaled_robot_has_real_mass_and_a_boxed_payload():
    from pace.registry import ROBOTS

    env, info = ROBOTS.get("leaper_phys")(0.4)
    try:
        model = env.unwrapped.model
        assert info.total_mass_kg == 15.0 and info.payload_kg == pytest.approx(6.0)
        assert float(model.body_mass.sum()) == pytest.approx(21.0, rel=1e-3)
        assert info.motor_nm == 80.0 and model.geom("payload").id >= 0
    finally:
        env.close()


def test_stock_robot_is_untouched_by_default():
    from pace.sim.leaper import make_env
    from pace.sim.model import stock_mass_kg

    env, info = make_env(0.2)
    env.close()
    assert env.spec.id == "Leaper-v1" and info.motor_nm == 150.0
    assert info.total_mass_kg == pytest.approx(stock_mass_kg())


def test_load_slows_the_scaled_robot_and_costs_energy():
    from pace.sim.rollout import walk

    light = walk("flat", 0, 0.0, "cpg:medium", seed=0, max_steps=300, robot="leaper_phys")
    heavy = walk("flat", 0, 0.4, "cpg:medium", seed=0, max_steps=300, robot="leaper_phys")
    assert not light.fell and not heavy.fell
    assert heavy.speed_mps < 0.92 * light.speed_mps
    assert heavy.energy_J / heavy.distance_m > 1.1 * light.energy_J / light.distance_m


def test_flat_heightfield_walks_like_the_plane():
    from pace.sim.heightfield import synth_tile
    from pace.sim.rollout import walk

    plane = walk("flat", 0, 0.0, "cpg:medium", seed=0, max_steps=200, robot="leaper_phys")
    field = walk(synth_tile(), 0, 0.0, "cpg:medium", seed=0, max_steps=200, robot="leaper_phys")
    assert not field.fell and field.site == "synth"
    assert field.speed_mps == pytest.approx(plane.speed_mps, rel=0.1)


def test_walk_on_a_tile_at_all_8_headings():
    from pace.core.types import WalkRecord
    from pace.sim.heightfield import HEADINGS_DEG, synth_tile
    from pace.sim.rollout import walk

    tile = synth_tile(slope_deg=3, roughness_m=0.005, size_m=8, cell_m=0.1)
    records = [walk(tile, h, 0.2, "cpg:medium", 0, 60, robot="leaper_phys") for h in HEADINGS_DEG]
    assert all(isinstance(r, WalkRecord) and r.tile_id == tile.tile_id for r in records)
    assert [r.heading_deg for r in records] == [float(h) for h in HEADINGS_DEG]
    assert len({r.walk_id for r in records}) == 8
    assert all(np.isfinite(r.energy_J) and r.t_end_s > 0 for r in records)
    with pytest.raises(ValueError):
        walk(tile, 30, 0.0, "cpg:medium", 0, 10)


def test_gaining_height_on_a_hill_is_not_a_fall():
    """ARC-RL's rule (torso z within 0.2-1.0 m) is applied above the local ground."""
    from pace.sim.heightfield import synth_tile
    from pace.sim.leaper import make_env
    from pace.sim.model import PhysScale

    tile = synth_tile(slope_deg=20, size_m=8, cell_m=0.1)
    env, _ = make_env(0.0, scale=PhysScale(), terrain=tile)
    try:
        env.reset(seed=0)
        u = env.unwrapped
        qpos, qvel = u.data.qpos.copy(), u.data.qvel.copy()
        qpos[0] = 4.0
        qpos[2] = u.ground_z(4.0, 0.0) + 0.45  # well above z = 1.0, standing on the hill
        u.set_state(qpos, qvel)
        assert qpos[2] > 1.0 and u.is_healthy
        qpos[2] = u.ground_z(4.0, 0.0) + 0.1
        u.set_state(qpos, qvel)
        assert not u.is_healthy
    finally:
        env.close()


def test_walk_ends_at_the_far_side_of_the_tile():
    from pace.sim.heightfield import synth_tile
    from pace.sim.rollout import walk

    r = walk(synth_tile(size_m=5, cell_m=0.1), 0, 0.0, "cpg:medium", 0, 400, robot="leaper_phys")
    assert not r.fell and 2.0 <= r.distance_m < 2.3 and r.t_end_s < 20.0


def test_walk_terrain_cli_writes_synth_site(tmp_path, monkeypatch):
    monkeypatch.setenv("PACE_RUNS", str(tmp_path / "runs"))
    import pandas as pd
    from typer.testing import CliRunner

    from pace.cli import app

    out = tmp_path / "walks"
    res = CliRunner().invoke(
        app,
        ["walk-terrain", "--slopes", "0,3", "--roughness", "0", "--headings", "0,180",
         "--loads", "0,0.4", "--seeds", "1", "--steps", "20", "--out", str(out)],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    df = pd.read_parquet(next(out.glob("site=synth/part-*.parquet")))
    assert len(df) == 8 and df["walk_id"].is_unique and set(df["heading_deg"]) == {0.0, 180.0}
