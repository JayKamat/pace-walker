import pandas as pd
import pytest

from pace import report


def _table(root):
    rows = []
    for i, (site, tile, heading, load, fell, cot) in enumerate(
        [
            ("flat", "flat", 0, 0.0, False, 4.0),
            ("flat", "flat", 0, 0.4, False, 4.5),
            ("flat", "flat", 0, 0.0, False, 400.0),  # stock robot: left out of the flat table
            ("synth", "s0_r0_t0_a0_0", 0, 0.0, False, 4.0),
            ("synth", "s4_r0.01_t0_a0_0", 0, 0.4, True, 4.0),
            ("synth", "s4_r0.01_t0_a0_0", 180, 0.4, False, 4.0),
        ]
    ):
        rows.append(
            dict(
                walk_id=f"w{i}",
                site=site,
                tile_id=tile,
                terrain_class=None,
                heading_deg=float(heading),
                load_frac=load,
                walker="cpg",
                gait='{"preset": "medium"}',
                seed=0,
                fell=fell,
                t_end_s=10.0,
                distance_m=5.0,
                speed_mps=0.5,
                energy_J=3000.0 * (1 + load),
                cot=cot,
            )
        )
    df = pd.DataFrame(rows)
    for site, g in df.groupby("site"):
        d = root / f"site={site}"
        d.mkdir(parents=True)
        g.drop(columns="site").to_parquet(d / "part-a.parquet", index=False)
        g.drop(columns="site").to_parquet(d / "part-b.parquet", index=False)  # duplicate ids


def test_tables_and_figure_from_a_small_walk_table(tmp_path):
    _table(tmp_path / "walks")
    df = report.read_walks(tmp_path / "walks")
    assert len(df) == 6 and df["walk_id"].is_unique and set(df["preset"]) == {"medium"}
    t = report.load_effect_tables(df)
    assert list(t["flat"]["walks"]) == [1, 1]
    assert t["flat"]["energy_per_m"].tolist() == pytest.approx([600.0, 840.0])
    up = t["uphill"].set_index(["slope_deg", "load_frac"])["fall_rate"]
    assert up[(4.0, 0.4)] == 1.0 and up[(0.0, 0.0)] == 0.0
    assert t["max_slope"] == 4.0
    out = report.load_effect_figure(tmp_path / "walks", tmp_path / "fig.png")
    assert out.stat().st_size > 10_000


def test_dataset_tables_and_figure(tmp_path):
    _table(tmp_path / "walks")
    t = report.dataset_tables(report.read_walks(tmp_path / "walks"))
    sites = t["sites"].set_index("site")
    assert sites.loc["synth", "walks"] == 3 and sites.loc["synth", "falls"] == 1
    assert sites.loc["flat", "km"] == pytest.approx(0.015) and t["columns"] == 15
    assert t["slope_heading"].loc[4.0, 0.0] == 1.0 and t["slope_heading"].loc[4.0, 180.0] == 0.0
    out = report.dataset_figure(tmp_path / "walks", tmp_path / "slot23.png")
    assert out.stat().st_size > 10_000


def test_dataset_figure_needs_terrain_walks(tmp_path):
    _table(tmp_path / "walks")
    df = report.read_walks(tmp_path / "walks")
    with pytest.raises(ValueError, match="terrain_walks"):
        report.dataset_tables(df[df["site"] == "flat"])


def test_missing_walk_table_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="pace run"):
        report.read_walks(tmp_path)
