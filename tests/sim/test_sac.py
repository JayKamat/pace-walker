"""SAC walker: load-aware env, a tiny training run, checkpoint reload and the fine-tune."""

import numpy as np
import pytest

pytestmark = pytest.mark.sim

TINY = dict(steps=120, eval_every=60, eval_episodes=1, start_steps=40, width=16)


def test_load_env_appends_the_load_and_draws_it_per_episode():
    from pace.train.env import LoadEnv

    env = LoadEnv("leaper_phys", [0.0, 0.4])
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == env.observation_space.shape and obs[-1] == env.load
        seen = {env.reset()[0][-1] for _ in range(20)}
        assert seen == {0.0, 0.4}
        obs, _ = env.reset(options={"load": 0.4})
        assert obs[-1] == 0.4
        assert env.env.unwrapped.model.body_mass.sum() == pytest.approx(1.4 * env.base_mass_kg)
        obs2, reward, *_ = env.step(env.action_space.sample())
        assert obs2[-1] == 0.4 and np.isfinite(reward)
        with pytest.raises(ValueError):
            env.reset(options={"load": 0.3})
    finally:
        env.close()


def test_load_env_same_seed_same_start():
    from pace.train.env import LoadEnv

    a, b = LoadEnv("leaper_phys", [0.0, 0.2]), LoadEnv("leaper_phys", [0.0, 0.2])
    try:
        assert np.array_equal(a.reset(seed=5)[0], b.reset(seed=5)[0])
    finally:
        a.close()
        b.close()


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    from pace.train.sac import train_sac

    out = tmp_path_factory.mktemp("sac")
    rows = train_sac(out, loads=[0.0], eval_loads=[0.0, 0.4], seed=0, **TINY)
    return out, rows


def test_train_writes_curve_and_checkpoint(base_run):
    from pace.train.sac import CHECKPOINT, CURVE_FIELDS, load_checkpoint

    out, rows = base_run
    assert [(r["step"], r["load"]) for r in rows] == [(60, 0.0), (60, 0.4), (120, 0.0), (120, 0.4)]
    assert set(rows[0]) == set(CURVE_FIELDS)
    assert len((out / "curve.csv").read_text().splitlines()) == 5
    ckpt = load_checkpoint(out / CHECKPOINT)
    assert ckpt["robot"] == "leaper_phys" and ckpt["step"] == 120 and ckpt["loads"] == [0.0]


def test_sac_walker_walks_through_the_walk_table_path(base_run):
    from pace.sim.rollout import walk
    from pace.train.sac import CHECKPOINT

    out, _ = base_run
    a = walk("flat", 0, 0.2, f"sac:{out / CHECKPOINT}", seed=1, max_steps=20, robot="leaper_phys")
    b = walk("flat", 0, 0.2, f"sac:{out / CHECKPOINT}", seed=1, max_steps=20, robot="leaper_phys")
    assert a.walker == "sac" and (a.distance_m, a.energy_J) == (b.distance_m, b.energy_J)


def test_sac_walker_reads_the_load_from_the_model(base_run):
    from pace.registry import ROBOTS, WALKERS
    from pace.train.sac import CHECKPOINT

    env, _ = ROBOTS.get("leaper_phys")(0.4)
    try:
        env.reset(seed=0)
        walker = WALKERS.get("sac")(env, str(base_run[0] / CHECKPOINT))
        assert walker.load == pytest.approx(0.4)
        assert walker.act().shape == (12,)
    finally:
        env.close()


def test_finetune_runs_the_stages_and_stops_on_the_rule(base_run, tmp_path):
    from pace.train.finetune import finetune
    from pace.train.sac import CHECKPOINT

    out, _ = base_run
    kwargs = {k: v for k, v in TINY.items() if k not in ("steps", "width")}
    # frac far below any reward: the rule fires at the first evaluation of each stage
    ckpt, log = finetune(out / CHECKPOINT, loads=[0.2, 0.4], budget=120, out_dir=tmp_path,
                         frac=-1e9, **kwargs)  # fmt: skip
    assert ckpt == tmp_path / "load_40" / CHECKPOINT and ckpt.exists()
    assert sorted({r["stage"] for r in log}) == [0.2, 0.4]
    assert sorted({r["step"] for r in log}) == [60, 120]  # each stage stopped after 60 steps
    assert all(r["stopped"] for r in log)
    # a rule that can never fire: the stage uses its whole budget
    _, log = finetune(out / CHECKPOINT, loads=[0.2], budget=120, out_dir=tmp_path / "b",
                      frac=1e9, **kwargs)  # fmt: skip
    assert max(r["step"] for r in log) == 120 and not any(r["stopped"] for r in log)
