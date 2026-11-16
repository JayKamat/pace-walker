import json
import math
from dataclasses import fields

import pytest

pytestmark = pytest.mark.sim


def test_walk_returns_full_record():
    from pace.sim.rollout import WalkRecord, walk

    r = walk("flat", 0, 0.2, "cpg:medium", seed=0, max_steps=40)
    assert isinstance(r, WalkRecord)
    for f in fields(WalkRecord):
        if f.name != "terrain_class":
            assert getattr(r, f.name) is not None, f.name
    assert r.site == "flat" and r.walker == "cpg" and json.loads(r.gait) == {"preset": "medium"}
    assert r.t_end_s == pytest.approx(40 * 0.05)
    assert r.speed_mps == pytest.approx(r.distance_m / r.t_end_s)
    assert r.energy_J > 0 and not r.fell


def test_cot_uses_body_plus_load_mass():
    from pace.sim.leaper import make_env
    from pace.sim.rollout import walk

    r = walk("flat", 0, 0.4, "medium", seed=1, max_steps=40)
    env, info = make_env(0.4)
    env.close()
    mass = info.total_mass_kg + info.payload_kg
    assert r.cot == pytest.approx(r.energy_J / (mass * 9.81 * r.distance_m))


def test_same_seed_same_record_and_id():
    from pace.sim.rollout import walk

    a = walk("flat", 0, 0.0, "cpg:fast", seed=3, max_steps=30)
    b = walk("flat", 0, 0.0, "cpg:fast", seed=3, max_steps=30)
    assert a == b
    c = walk("flat", 0, 0.2, "cpg:fast", seed=3, max_steps=30)
    assert c.walk_id != a.walk_id


def test_rejects_what_is_not_built_yet():
    from pace.sim.rollout import walk

    with pytest.raises(NotImplementedError):
        walk("quincy:12", 0, 0.0, "cpg:medium", seed=0)
    with pytest.raises(NotImplementedError):
        walk("flat", 0, 0.0, "mpc:base", seed=0)
    with pytest.raises(FileNotFoundError):  # the sac walker needs a trained checkpoint file
        walk("flat", 0, 0.0, "sac:no_such_checkpoint.pt", seed=0)
    with pytest.raises(ValueError):
        walk("flat", 0, 0.5, "cpg:medium", seed=0)


def test_walk_log_cli_writes_partitioned_table(tmp_path, monkeypatch):
    monkeypatch.setenv("PACE_RUNS", str(tmp_path / "runs"))
    from typer.testing import CliRunner

    from pace.cli import app

    out = tmp_path / "walks"
    res = CliRunner().invoke(
        app,
        ["walk-log", "--presets", "slow", "--loads", "0,0.2", "--seeds", "2", "--steps", "20",
         "--out", str(out)],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    parts = list(out.glob("site=flat/part-*.parquet"))
    assert len(parts) == 1
    import duckdb

    df = duckdb.sql(
        f"SELECT * FROM read_parquet('{out}/*/*.parquet', hive_partitioning = true)"
    ).df()
    assert len(df) == 4 and df["walk_id"].is_unique and set(df["site"]) == {"flat"}
    assert {"walk_id", "terrain_class", "energy_J", "cot", "t_end_s"} <= set(df.columns)
    assert not math.isnan(df["speed_mps"].iloc[0])
