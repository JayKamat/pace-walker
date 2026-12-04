"""Comparison helpers that need no MuJoCo: fall counts and the side-by-side chart."""

import json

from pace.compare import fall_counts, plot_compare


def _summary(tmp_path, name, falls):
    rows = [
        {"stress": "none", "kind": "none", "level": 0, "walks": 30, "falls": 0},
        {"stress": "push 2 m/s", "kind": "push", "level": 2.0, "walks": 30, "falls": falls},
        {"stress": "all at once", "kind": "combined", "level": 1, "walks": 30, "falls": 30},
    ]
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(rows))
    return str(p)


def test_fall_counts_reads_falls_and_walks(tmp_path):
    p = _summary(tmp_path, "a", 7)
    assert fall_counts(p)["push 2 m/s"] == (7, 30)
    assert fall_counts("") == {}
    assert fall_counts(str(tmp_path / "missing.json")) == {}


def test_plot_compare_writes_a_figure(tmp_path):
    a, b = _summary(tmp_path, "a", 7), _summary(tmp_path, "b", 3)
    out = tmp_path / "fig.png"
    plot_compare([("before", a), ("after", b)], out, "test")
    assert out.stat().st_size > 10_000
