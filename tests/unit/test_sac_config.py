import pytest

from pace.config import SacFinetuneConfig, SacTrainConfig, from_dict


def test_defaults_match_the_plan():
    cfg = from_dict(SacTrainConfig, {})
    assert (cfg.robot, cfg.loads, cfg.seeds, cfg.steps) == ("leaper_phys", [0.0], 3, 1_000_000)
    ft = from_dict(SacFinetuneConfig, {})
    assert (ft.stages, ft.stop_frac, ft.unloaded_every) == ([0.1, 0.2, 0.4], 0.9, 5)


@pytest.mark.parametrize("bad", [{"loads": [0.5]}, {"eval_every": 0}, {"robot": "spot"}])
def test_bad_train_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        from_dict(SacTrainConfig, bad)


@pytest.mark.parametrize("bad", [{"stages": []}, {"stop_frac": 0}, {"unloaded_every": 1}])
def test_bad_finetune_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        from_dict(SacFinetuneConfig, bad)


def test_stage_loads_are_one_in_five_unloaded():
    from pace.train.finetune import stage_loads, stop_rule

    assert stage_loads(0.2) == [0.2, 0.2, 0.2, 0.2, 0.0]
    assert stop_rule(90.0, 100.0) and not stop_rule(89.0, 100.0)


def test_summarize_curve_takes_the_last_evaluation_per_seed():
    from pace.experiments import summarize_curve

    rows = [
        dict(seed=s, step=t, load=0.0, eval_return=r, speed_mps=0.1, fell_frac=0.0)
        for s, t, r in [(0, 10, 1.0), (0, 20, 3.0), (1, 10, 2.0), (1, 20, 5.0)]
    ]
    out = summarize_curve(rows)
    assert out.eval_return.tolist() == [4.0] and out.seeds.tolist() == [2]


def test_go1_finetune_defaults_and_checks():
    from pace.config import Go1FinetuneConfig

    cfg = from_dict(Go1FinetuneConfig, {})
    assert cfg.loads == [0.0, 0.4] and cfg.eval_loads == [0.0, 0.2, 0.4]
    for bad in ({"loads": [0.4, 0.0]}, {"loads": [0.0]}, {"flat_share": 2}, {"workers": 0}):
        with pytest.raises(ValueError):
            from_dict(Go1FinetuneConfig, bad)
