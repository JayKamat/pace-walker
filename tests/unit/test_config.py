from pathlib import Path

import pytest

from pace.config import (
    EXPERIMENTS,
    WalkLogConfig,
    configs_dir,
    from_dict,
    load_experiment,
    load_yaml,
    parse_overrides,
)


def test_repo_configs_parse():
    metrics = load_yaml("metrics")
    assert metrics["fall"]["healthy_z_m"] == [0.2, 1.0]
    assert "sites" in load_yaml("sites")
    assert "fall_usd" in load_yaml("prices")


@pytest.mark.parametrize("name", sorted(EXPERIMENTS))
def test_experiment_files_load(name):
    kind, cfg = load_experiment(configs_dir() / "experiments" / f"{name}.yaml")
    assert kind == name and isinstance(cfg, EXPERIMENTS[name])


def test_overrides_are_yaml_values():
    assert parse_overrides(["workers=4", "loads=[0, 0.2]", "robot=leaper"]) == {
        "workers": 4,
        "loads": [0, 0.2],
        "robot": "leaper",
    }
    _, cfg = load_experiment(configs_dir() / "experiments" / "walk_log.yaml", ["workers=3"])
    assert cfg.workers == 3


@pytest.mark.parametrize(
    "bad", [{"lodas": [0.0]}, {"loads": [0.5]}, {"workers": 0}, {"robot": "spot"}]
)
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        from_dict(WalkLogConfig, bad)


def test_experiment_name_must_exist(tmp_path: Path):
    f = tmp_path / "x.yaml"
    f.write_text("experiment: nope\n")
    with pytest.raises(ValueError):
        load_experiment(f)


def test_terrain_walk_config_checks_its_lists():
    from pace.config import TerrainWalkConfig, from_dict

    cfg = from_dict(TerrainWalkConfig, {"slopes": [0, 4], "headings": [0, 180]})
    assert cfg.robot == "leaper_phys" and cfg.loads == [0.0, 0.2, 0.4]
    for bad in ({"headings": [30]}, {"slopes": [-1]}, {"roughness": []}, {"loads": [0.9]}):
        with pytest.raises(ValueError):
            from_dict(TerrainWalkConfig, bad)
