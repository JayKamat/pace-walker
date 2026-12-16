"""Candidate routes for job A on the Quincy lidar map (PROTOTYPE, waits for pace.planner).

Each candidate is a least-cost path on the 2 m grid with a different edge cost:
    length + lam * (-ln(1 - p_slope)) + mu * uphill_m + nu * downhill_m
p_slope is the stand-in planner's ILLUSTRATIVE slope curve; uphill/downhill penalties stand for
motor heat (climbing with a load heats the knees). Routes are saved in the robot frame of
quincy_job("A") so follow_route_go1(xy=...) can walk them.
uv run python candidates.py <out.npz>"""
import math
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from pace.config import load_yaml
from pace.play import ROUTE_CELL_M, fetch_quincy_window, illustrative_risk, quincy_job

SETTINGS = {  # name: (lam, mu, nu)
    "shortest": (0.0, 0.0, 0.0),
    "risk30": (30.0, 0.0, 0.0),
    "least_cost": (100.0, 0.0, 0.0),
    "risk300": (300.0, 0.0, 0.0),
    "risk1000": (1000.0, 0.0, 0.0),
    "climb10": (100.0, 10.0, 0.0),
    "climb30": (100.0, 30.0, 0.0),
    "climb30_down10": (100.0, 30.0, 10.0),
    "climb100": (100.0, 100.0, 0.0),
    "climb100_down30": (100.0, 100.0, 30.0),
}


def main(out):
    j = load_yaml("sites")["sites"]["quincy"]["jobs"]["A"]
    d = np.load(fetch_quincy_window())
    z, w0, n0 = d["z"].astype(float), float(d["west_m"]), float(d["north_m"])
    c = int(ROUTE_CELL_M)
    h, w = z.shape[0] // c, z.shape[1] // c
    zc = z[: h * c, : w * c].reshape(h, c, w, c).mean(axis=(1, 3))
    to_rc = lambda e, n: (int((n0 - n) // ROUTE_CELL_M), int((e - w0) // ROUTE_CELL_M))  # noqa: E731
    s_rc, g_rc = to_rc(*j["start"]), to_rc(*j["goal"])
    gy, gx = np.gradient(zc, ROUTE_CELL_M)
    risk = -np.log1p(-illustrative_risk(np.degrees(np.arctan(np.hypot(gx, gy)))))
    idx = np.arange(h * w).reshape(h, w)
    tile, ref_xy, info = quincy_job("A", "least_cost")
    origin = info["en"][1] - ref_xy[1]
    half = tile.size_m / 2
    routes = {}
    for name, (lam, mu, nu) in SETTINGS.items():
        rows, cols, wts = [], [], []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == dx == 0:
                    continue
                a = idx[max(0, -dy): h - max(0, dy), max(0, -dx): w - max(0, dx)].ravel()
                b = idx[max(0, dy): h - max(0, -dy), max(0, dx): w - max(0, -dx)].ravel()
                dz = zc.flat[b] - zc.flat[a]
                wt = (ROUTE_CELL_M * math.hypot(dy, dx) * (1 + 1e-3 * (lam == 0))
                      + lam * risk.flat[b] + mu * np.maximum(dz, 0) + nu * np.maximum(-dz, 0))
                rows.append(a); cols.append(b); wts.append(wt + (1e-3 * risk.flat[b] if lam == 0 else 0))
        G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w,) * 2).tocsr()
        _, pred = dijkstra(G, indices=idx[s_rc], return_predecessors=True)
        path = [idx[g_rc]]
        while pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        rc = np.array(np.unravel_index(path[::-1], (h, w))).T
        en = np.column_stack([w0 + (rc[:, 1] + 0.5) * c, n0 - (rc[:, 0] + 0.5) * c])
        xy = en - origin
        xy[0] = (0.0, 0.0)
        if np.abs(xy[:, 1]).max() > half - 2 or xy[:, 0].min() < -2:  # the sim tile starts at the robot
            print(name, "leaves the corridor, skipped"); continue
        key = tuple(map(tuple, rc))
        if any(key == r["key"] for r in routes.values()):
            print(name, "same as an earlier route, skipped"); continue
        zz = zc[rc[:, 0], rc[:, 1]]; dzz = np.diff(zz)
        seg = ROUTE_CELL_M * np.hypot(*np.diff(rc, axis=0).T)
        routes[name] = dict(key=key, xy=xy, length_m=float(seg.sum()), climb_m=float(dzz[dzz > 0].sum()),
                            descent_m=float(-dzz[dzz < 0].sum()),
                            max_grade_deg=float(np.degrees(np.arctan(np.abs(dzz) / seg)).max()),
                            p_fall_illustrative=float(1 - math.exp(-risk[rc[1:, 0], rc[1:, 1]].sum())))
        r = routes[name]
        print(f"{name:16s} {r['length_m']:6.0f} m  climb {r['climb_m']:5.1f}  descent {r['descent_m']:5.1f}  "
              f"max grade {r['max_grade_deg']:4.1f}  p_fall(illus) {r['p_fall_illustrative']:.3f}")
    np.savez(out, names=list(routes), **{f"xy_{n}": r["xy"] for n, r in routes.items()},
             stats=np.array([[r[k] for k in ("length_m", "climb_m", "descent_m", "max_grade_deg", "p_fall_illustrative")]
                             for r in routes.values()]))


if __name__ == "__main__":
    main(sys.argv[1])
