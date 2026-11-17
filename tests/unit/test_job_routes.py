import pandas as pd
import pytest

from pace import report
from pace.config import JobRoutesConfig, configs_dir, from_dict, load_experiment
from pace.experiments import routes_markdown, summarize_routes


def _rows():
    rows = []
    for gait, falls in (("stock", 6), ("terrain_gait", 1)):
        for route, extra in (("least_cost", 0), ("shortest", 20)):
            for load in (0.0, 0.4):
                rows.append(
                    dict(job="A", route=route, gait=gait, load_frac=load, seed=0, reached=True,
                         time_min=30.0 + 10 * load, falls=falls + extra, stalls=2,
                         route_m=393.1 if route == "least_cost" else 360.0, walked_m=700.0,
                         assisted_m=36.0, unaided_frac=0.9, plan_p_fall=0.07)
                )  # fmt: skip
    return rows


def test_job_routes_yaml_is_the_54_run_batch():
    name, cfg = load_experiment(configs_dir() / "experiments" / "job_routes.yaml")
    assert name == "job_routes" and cfg.job == "A" and cfg.robot == "leaper_phys"
    assert len(cfg.gaits) * len(cfg.routes) * len(cfg.loads) * cfg.seeds == 54


@pytest.mark.parametrize(
    "bad",
    [{"job": "Z"}, {"routes": ["scenic"]}, {"gaits": ["moonwalk"]}, {"loads": [0.9]},
     {"walker": "sac"}, {"preset": "sprint"}, {"routes": []}],
)  # fmt: skip
def test_job_routes_config_rejects_bad_values(bad):
    with pytest.raises((ValueError, KeyError)):
        from_dict(JobRoutesConfig, bad)


def test_summary_is_one_row_per_route_and_gait():
    s = summarize_routes(_rows())
    assert len(s) == 4 and list(s["runs"]) == [2, 2, 2, 2]
    row = s[(s["route"] == "shortest") & (s["gait"] == "stock")].iloc[0]
    assert row["falls"] == 26 and row["time_min"] == pytest.approx(32.0)
    text = routes_markdown(s, JobRoutesConfig())
    assert (
        "Simulation only" in text and "| shortest | stock | 2 | 2/2 | 360 | 32.0 | 26.0 |" in text
    )


def test_routes_figure_reads_the_newest_run(tmp_path):
    for name in ("20261101_000000_job_routes", "20261102_000000_job_routes"):
        (tmp_path / name).mkdir()
        pd.DataFrame(_rows()).to_csv(tmp_path / name / "results.csv", index=False)
    (tmp_path / "20261103_000000_job_routes").mkdir()  # unfinished run: no results.csv
    run = report.latest_run("job_routes", tmp_path)
    assert run.name.startswith("20261102")
    out = report.routes_figure(run, tmp_path / "routes.png")
    assert out.stat().st_size > 10_000
    with pytest.raises(FileNotFoundError, match="pace run"):
        report.latest_run("job_routes", tmp_path / "none")


def test_pipeline_figure_lists_every_stage(tmp_path):
    assert [s[0] for s in report.PIPELINE][:2] == ["Terrain", "Simulator"]
    assert {s[3] for s in report.PIPELINE} <= set(report.STATUS_COLORS)
    assert report.pipeline_figure(tmp_path / "p.png").stat().st_size > 10_000
