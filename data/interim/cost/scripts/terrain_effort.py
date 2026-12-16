"""Terrain effort model for the HYPOTHETICAL heavy-lift Go1 (SIMULATION ONLY, PROTOTYPE).

From the patch walks (patch_energy.py) fit, per load and commanded speed:
  power  P (W, battery)       linear in physics-shaped terms (lift work, roughness, rocks)
  speed  v (m/s, achieved)    linear
  falls  and stalls per run   logistic, turned into a hazard per metre
Terrain is described by rasters any lidar map gives (terrain_rasters): along-track grade,
local roughness (spread around a 9 m plane fit) and the 90th-percentile slope in 9 m.

uv run python terrain_effort.py <patch_energy prefix> <out_dir>
-> model.pkl, fit report, patch-type table and the figures."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

G = 9.81
ROBOT_KG = 85.5
ROCK_M = {"none": 0.0, "rocks15": 0.15, "rocks20": 0.20}
WIN = 9  # m, the window for roughness and p90 slope


def terrain_rasters(z: np.ndarray, cell: float = 1.0, win: int = WIN) -> dict:
    """Per-cell roughness (std of the residual after a local plane fit, m), mean slope and
    90th-percentile slope (deg) in a ``win`` x ``win`` cell window."""
    z = np.asarray(z, float)
    h = win // 2
    off = np.arange(-h, h + 1) * cell
    kx = np.tile(off, (win, 1))
    ky = kx.T
    n = win * win
    mz = ndimage.uniform_filter(z, win, mode="nearest")
    mzz = ndimage.uniform_filter(z * z, win, mode="nearest")
    cx = ndimage.correlate(z, kx / n, mode="nearest")
    cy = ndimage.correlate(z, ky / n, mode="nearest")
    vx = np.mean(off**2)
    var = mzz - mz**2 - cx**2 / vx - cy**2 / vx
    gy, gx = np.gradient(z, cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    return {"rough_m": np.sqrt(np.clip(var, 0, None)),
            "slope_mean_deg": ndimage.uniform_filter(slope, win, mode="nearest"),
            "slope_p90_deg": ndimage.percentile_filter(slope, 90, win, mode="nearest")}  # fmt: skip


def run_features(runs: pd.DataFrame, window_z: np.ndarray) -> pd.DataFrame:
    """Raster features averaged over each run's walking strip (4 m wide, centre line)."""
    R = terrain_rasters(window_z)
    out = {k: [] for k in R}
    for r, c, k in runs[["patch_r", "patch_c", "rot"]].itertuples(index=False):
        for name, ras in R.items():
            sub = np.rot90(ras[r : r + 21, c : c + 21][::-1], k)
            out[name].append(float(sub[8:13, 1:20].mean()))
    return runs.assign(**{f"t_{k}": v for k, v in out.items()})


def design(df: pd.DataFrame) -> np.ndarray:
    """Physics-shaped terms. M = robot + load (kg), v = commanded speed, g = grade."""
    M = ROBOT_KG + df.payload_kg.to_numpy()
    v = df.speed_cmd.to_numpy()
    g = df.grade.to_numpy()
    rough, p90, rock = df.t_rough_m.to_numpy(), df.t_slope_p90_deg.to_numpy(), df.rock_m.to_numpy()
    return np.column_stack([
        np.ones_like(M), v, M, M * v, M**2 / 1e3,            # gait effort and holding the load
        M * G * v * np.clip(g, 0, None),                      # lifting the load uphill (W)
        M * G * v * np.clip(-g, 0, None),                     # braking downhill (W)
        M * rough, M * p90 / 10, M * rock, v * rough,         # uneven ground
    ])  # fmt: skip


TERMS = ["1", "v", "M", "M·v", "M²", "lift M·g·v·up", "brake M·g·v·down", "M·rough",
         "M·p90/10", "M·rock", "v·rough"]  # fmt: skip
HAZ = ["1", "kg", "v", "rough", "p90", "rock", "up", "down", "p90²", "up²", "down²"]


def hazard_x(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(df)), df.payload_kg / 90, df.speed_cmd, df.t_rough_m * 10,
                            df.t_slope_p90_deg / 10, df.rock_m * 10, np.clip(df.grade, 0, None) * 10,
                            np.clip(-df.grade, 0, None) * 10, (df.t_slope_p90_deg / 10) ** 2,
                            (np.clip(df.grade, 0, None) * 10) ** 2,
                            (np.clip(-df.grade, 0, None) * 10) ** 2])  # fmt: skip


class EffortModel:
    """Fitted terrain effort: power, speed and fall/stall hazards for an edge's terrain."""

    def __init__(self, bP, bV, bF, bS, ref_m):
        self.bP, self.bV, self.bF, self.bS, self.ref_m = bP, bV, bF, bS, ref_m

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = design(df)
        H = hazard_x(df)
        p_f = np.clip(1 / (1 + np.exp(-H @ self.bF)), 0, 1 - 1e-9)
        p_s = np.clip(1 / (1 + np.exp(-H @ self.bS)), 0, 1 - 1e-9)
        P = X @ self.bP
        v = np.clip(X @ self.bV, 0.05, None)
        return pd.DataFrame({"power_w": P, "speed_mps": v, "j_per_m": P / v,
                             "fall_per_m": -np.log1p(-p_f) / self.ref_m,
                             "stall_per_m": -np.log1p(-p_s) / self.ref_m}, index=df.index)  # fmt: skip


def fit_logit(H, y, l2=1e-2):
    from scipy.optimize import minimize

    def f(b):
        s = H @ b
        ll = np.sum(np.logaddexp(0, s) - y * s) + l2 * np.sum(b[1:] ** 2)
        g = H.T @ (1 / (1 + np.exp(-s)) - y) + 2 * l2 * np.r_[0, b[1:]]
        return ll, g

    return minimize(f, np.r_[np.log(y.mean() / (1 - y.mean() + 1e-9) + 1e-9), np.zeros(H.shape[1] - 1)],
                    jac=True, method="L-BFGS-B").x


def fit(runs: pd.DataFrame):
    clean = runs[~runs.fell & ~runs.stalled]
    X = design(clean)
    yP = (clean.E_electric / clean.time_s).to_numpy()
    yV = (clean.dist_m / clean.time_s).to_numpy()
    bP = np.linalg.lstsq(X, yP, rcond=None)[0]
    bV = np.linalg.lstsq(X, yV, rcond=None)[0]
    # hazards while walking: a fall or stall within the first metre is a start-up failure
    # (standing up from rest on a slope, half of all falls), not a cost of the ground walked
    walk = runs[~((runs.fell | runs.stalled) & (runs.dist_m < 1.0))]
    H = hazard_x(walk)
    bF = fit_logit(H, walk.fell.to_numpy(float))
    bS = fit_logit(H, walk.stalled.to_numpy(float))
    return EffortModel(bP, bV, bF, bS, ref_m=float(clean.dist_m.mean()))


def held_out_r2(runs: pd.DataFrame, folds: int = 5) -> dict:
    """R² of the linear power / speed models and a gradient-boosted reference, held-out patches."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    clean = runs[~runs.fell & ~runs.stalled].reset_index(drop=True)
    X = design(clean)
    groups = clean.patch_r * 1000 + clean.patch_c
    out = {}
    for name, y in (("power", clean.E_electric / clean.time_s), ("speed", clean.dist_m / clean.time_s),
                    ("j_per_m", clean.E_electric / clean.dist_m)):
        y = y.to_numpy()
        lin, gb = np.zeros_like(y), np.zeros_like(y)
        for tr, te in GroupKFold(folds).split(X, y, groups):
            if name == "j_per_m":
                bP = np.linalg.lstsq(X[tr], (clean.E_electric / clean.time_s).to_numpy()[tr], rcond=None)[0]
                bV = np.linalg.lstsq(X[tr], (clean.dist_m / clean.time_s).to_numpy()[tr], rcond=None)[0]
                lin[te] = (X[te] @ bP) / np.clip(X[te] @ bV, 0.05, None)
            else:
                lin[te] = X[te] @ np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            gb[te] = HistGradientBoostingRegressor(max_iter=300).fit(X[tr], y[tr]).predict(X[te])
        r2 = lambda p: 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)  # noqa: E731
        out[name] = {"linear": round(float(r2(lin)), 3), "boosted": round(float(r2(gb)), 3)}
    return out


def load_runs(prefix: str) -> pd.DataFrame:
    from pace.play import fetch_quincy_window

    runs = pd.read_csv(prefix + "_runs.csv")
    runs["rock_m"] = runs.rocks.map(ROCK_M)
    if "speed_cmd" not in runs:  # the first smoke test ran at 0.8 m/s only
        runs["speed_cmd"] = 0.8
    runs["stalled"] = ~runs.fell & (runs.dist_m < 9.0)
    z = np.load(fetch_quincy_window())["z"].astype(float)
    return run_features(runs, z)


if __name__ == "__main__":
    prefix, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(prefix)
    runs.to_csv(out / "runs_with_features.csv", index=False)
    m = fit(runs)
    pickle.dump(m, open(out / "effort_model.pkl", "wb"))
    print("power terms (W):", dict(zip(TERMS, np.round(m.bP, 3))))
    print("speed terms:", dict(zip(TERMS, np.round(m.bV, 4))))
    print("fall logit:", dict(zip(HAZ, np.round(m.bF, 3))))
    print("stall logit:", dict(zip(HAZ, np.round(m.bS, 3))))
    print("held-out-patch R²:", held_out_r2(runs))
    start = (runs.fell | runs.stalled) & (runs.dist_m < 1.0)
    print(f"start-up failures (first metre, left out of the hazards): {start.mean():.3f} of runs")
