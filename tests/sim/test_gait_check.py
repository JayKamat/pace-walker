from dataclasses import fields

import pytest

pytestmark = pytest.mark.sim


def test_short_episode_returns_full_row():
    from pace.gait.cpg_check import GaitRow, run_episode

    row = run_episode("medium", 0.0, seed=0, steps=40)
    for f in fields(GaitRow):
        assert getattr(row, f.name) is not None, f.name
    assert row.steps == 40
    assert not row.fell
    assert row.energy_rel > 0


def test_payload_adds_mass():
    from pace.gait.cpg_check import run_episode

    light = run_episode("medium", 0.0, seed=0, steps=40)
    heavy = run_episode("medium", 0.4, seed=0, steps=40)
    assert heavy.total_mass_kg > light.total_mass_kg
    assert heavy.payload_kg > 0


def test_step_log_writes_expected_columns(tmp_path):
    import pandas as pd

    from pace.gait.cpg_check import run_episode, write_step_log

    log: list = []
    run_episode("fast", 0.0, seed=0, steps=20, step_log=log)
    df = pd.read_parquet(write_step_log(log, tmp_path))
    assert len(df) == 20
    expected = {
        "t", "preset", "payload_frac", "seed", "torso_x", "torso_y", "torso_z",
        "roll", "pitch", "yaw", "vel_x", "ang_vel_z", "reward", "terminated",
        "info_x_velocity", "info_reward_forward", "info_gait_compliance",
        "action_fl_hip", "q_rr_ankle", "qd_rl_knee", "force_fr_hip",
        "fl_contact_force", "rr_in_contact", "fl_foot_z", "non_foot_ground_contacts",
    }  # fmt: skip
    assert expected <= set(df.columns)
    assert len([c for c in df.columns if c.startswith("action_")]) == 12
    assert df["t"].iloc[-1] == pytest.approx(1.0)
