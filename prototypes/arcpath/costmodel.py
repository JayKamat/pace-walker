"""Traversability model learned from the robot's own crossing rollouts.

For each terrain kind it learns, as a function of the severity parameter:
  * p_fail(param): chance that crossing a 6 m patch fails (fall or stuck), by logistic regression
  * extra seconds per meter compared with flat ground, by linear regression on successful crossings
and turns them into per-meter costs a planner can add up along a path.
"""
from __future__ import annotations

import json
import math

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

from .terrain import KINDS

PATCH_LEN = 6.0      # meters of terrain crossed in each data-collection rollout
FINISH_X = 10.0      # rollout distance from the start


class TraversabilityModel:
    def __init__(self):
        self.sec_per_m_flat = None
        self.fail = {}    # kind -> (intercept, coef) on scaled param, or ("const", p)
        self.slow = {}    # kind -> (intercept, coef) extra s/m vs param
        self.scale = {"rubble": 100.0, "step": 100.0, "dome": 1.0}   # m -> cm for heights

    # ---------- fitting ----------
    def fit(self, rows: list[dict]) -> "TraversabilityModel":
        flat = [r["t_cross"] for r in rows if r["param"] == 0 and r["crossed"]]
        if not flat:
            raise ValueError("need flat-ground (param = 0) crossings to calibrate speed")
        t_flat = float(np.mean(flat))
        self.sec_per_m_flat = t_flat / FINISH_X
        for kind in KINDS:
            rs = [r for r in rows if r["kind"] == kind]
            if not rs:
                raise ValueError(f"no rollouts for kind {kind!r}")
            x = np.array([[r["param"] * self.scale[kind]] for r in rs])
            y = np.array([0 if r["crossed"] else 1 for r in rs])
            if y.min() == y.max():
                self.fail[kind] = ("const", float(y[0]))
            else:
                m = LogisticRegression(C=10.0).fit(x, y)
                self.fail[kind] = (float(m.intercept_[0]), float(m.coef_[0, 0]))
            ok = [r for r in rs if r["crossed"]]
            if len(ok) >= 2:
                xs = np.array([[r["param"] * self.scale[kind]] for r in ok])
                extra = np.array([max(0.0, (r["t_cross"] - t_flat) / PATCH_LEN) for r in ok])
                m = LinearRegression().fit(xs, extra)
                self.slow[kind] = (float(m.intercept_), max(0.0, float(m.coef_[0])))
            else:
                self.slow[kind] = (0.0, 0.0)
        return self

    # ---------- prediction ----------
    def p_fail(self, kind: str, param: float) -> float:
        f = self.fail[kind]
        if f[0] == "const":
            return f[1]
        z = f[0] + f[1] * param * self.scale[kind]
        return float(1 / (1 + math.exp(-z)))

    def hazard_per_m(self, kind: str, param: float) -> float:
        """Failure hazard rate: P(survive d meters) = exp(-hazard * d)."""
        p = min(max(self.p_fail(kind, param), 0.0), 0.999)
        return -math.log(1 - p) / PATCH_LEN

    def sec_per_m(self, kind: str, param: float) -> float:
        b, a = self.slow[kind]
        return self.sec_per_m_flat + max(0.0, b + a * param * self.scale[kind])

    # ---------- evaluation ----------
    def brier(self, rows: list[dict]) -> float:
        """Mean squared error of predicted failure probability on held-out rollouts."""
        return float(np.mean([(self.p_fail(r["kind"], r["param"]) - (0 if r["crossed"] else 1)) ** 2 for r in rows]))

    # ---------- persistence ----------
    def to_dict(self):
        return dict(sec_per_m_flat=self.sec_per_m_flat, fail=self.fail, slow=self.slow, scale=self.scale)

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.sec_per_m_flat = d["sec_per_m_flat"]
        m.fail = {k: tuple(v) for k, v in d["fail"].items()}
        m.slow = {k: tuple(v) for k, v in d["slow"].items()}
        m.scale = d["scale"]
        return m

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))
