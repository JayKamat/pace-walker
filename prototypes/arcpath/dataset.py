"""Build the traversability dataset: the robot crossing test patches at many severity levels."""
from __future__ import annotations

import csv

from .sim import cross_patch

LEVELS = {
    "rubble": [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],   # rock height, m
    "step": [0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.14],     # block height, m
    "dome": [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0],                    # max slope, deg
}
FIELDS = ["kind", "param", "seed", "crossed", "fell", "t_cross", "x_end", "sim_s"]


def collect(seeds=range(10), levels=LEVELS, progress=None) -> list[dict]:
    rows = []
    for kind, params in levels.items():
        for p in params:
            for s in seeds:
                rows.append(cross_patch(kind, p, s))
            if progress:
                progress(kind, p, rows[-len(seeds):])
    return rows


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def load_csv(path) -> list[dict]:
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            out.append(dict(kind=r["kind"], param=float(r["param"]), seed=int(r["seed"]),
                            crossed=r["crossed"] == "True", fell=r["fell"] == "True",
                            t_cross=float(r["t_cross"]) if r["t_cross"] else None,
                            x_end=float(r["x_end"]), sim_s=float(r["sim_s"])))
    return out
