"""Cost-optimal route for job A from the terrain effort model (SIMULATION ONLY, PROTOTYPE;
waits for Henry's pace.planner / pace.cost).

Every edge of the 2 m grid gets, from its terrain (grade along the edge, roughness, p90 slope)
and the load, a predicted battery energy, time, fall and stall hazard at each speed. Its price:

    $ = hours x (robot + operator) + kWh x electricity + falls x C_fall + assists x assist time

and the planner picks the speed per edge that minimises it. Routes compared: shortest, least
energy, fastest, least $ (PACE) and the 7 earlier candidates (candidates.npz).
uv run python route_cost.py <effort_model.pkl> <prices.yaml> <payload_kg> <out_prefix> [rock_m]"""

import math
import pickle
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, "data/interim/cost/scripts")
from terrain_effort import EffortModel, terrain_rasters  # noqa: E402,F401

from pace.config import load_yaml  # noqa: E402
from pace.play import ROUTE_CELL_M, fetch_quincy_window, quincy_job  # noqa: E402

SPEEDS = (0.5, 0.8, 1.1)


def rates(P: dict) -> dict:
    robot_h = P["robot_price_usd"] / P["robot_life_hours"] * (1 + P["robot_upkeep_frac"])
    return {"per_h": robot_h + P["operator_usd_per_hour"], "kwh": P["energy_usd_per_kwh"],
            "fall": P["fall_usd"], "assist_h": P["assist_min"] / 60}  # fmt: skip


def grid():
    d = np.load(fetch_quincy_window())
    z, w0, n0 = d["z"].astype(float), float(d["west_m"]), float(d["north_m"])
    c = int(ROUTE_CELL_M)
    h, w = z.shape[0] // c, z.shape[1] // c
    block = lambda a: a[: h * c, : w * c].reshape(h, c, w, c).mean(axis=(1, 3))  # noqa: E731
    R = {k: block(v) for k, v in terrain_rasters(z).items()}
    return block(z), R, w0, n0, h, w


def edges(zc, R, h, w):
    idx = np.arange(h * w).reshape(h, w)
    A, B, D = [], [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            A.append(idx[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)].ravel())
            B.append(idx[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)].ravel())
            D.append(np.full(A[-1].size, ROUTE_CELL_M * math.hypot(dy, dx)))
    a, b, d = np.concatenate(A), np.concatenate(B), np.concatenate(D)
    e = pd.DataFrame({"a": a, "b": b, "d": d, "grade": (zc.flat[b] - zc.flat[a]) / d})
    for k, v in R.items():  # terrain of the edge: mean of its two cells
        e[f"t_{k}"] = 0.5 * (v.flat[a] + v.flat[b])
    return e, idx


def edge_costs(e, model, kg, rock_m, rt):
    """Per edge and speed: time, energy, falls, stalls, $; then the cheapest speed per edge."""
    out = []
    for v in SPEEDS:
        f = e.assign(payload_kg=kg, speed_cmd=v, rock_m=rock_m)
        p = model.predict(f)
        t = e.d / p.speed_mps
        q = pd.DataFrame({"speed": v, "time_s": t, "energy_j": p.power_w * t,
                          "falls": p.fall_per_m * e.d, "stalls": p.stall_per_m * e.d})  # fmt: skip
        q["usd_time"] = (q.time_s / 3600 + (q.falls + q.stalls) * rt["assist_h"]) * rt["per_h"]
        q["usd_energy"] = q.energy_j / 3.6e6 * rt["kwh"]
        q["usd_fall"] = q.falls * rt["fall"]
        q["usd"] = q.usd_time + q.usd_energy + q.usd_fall
        out.append(q)
    stack = np.stack([q.usd.to_numpy() for q in out])
    best = stack.argmin(axis=0)
    chosen = pd.DataFrame({c: np.choose(best, [q[c].to_numpy() for q in out]) for c in out[0].columns})
    return chosen, dict(zip(SPEEDS, out))


def shortest_path(e, weights, n, s, g):
    G = coo_matrix((weights + 1e-9, (e.a, e.b)), shape=(n, n)).tocsr()
    _, pred = dijkstra(G, indices=s, return_predecessors=True)
    path = [g]
    while pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    return np.array(path[::-1])


def price_path(path, e_index, table):
    """Sum an edge table along a node path."""
    rows = [e_index[(a, b)] for a, b in zip(path[:-1], path[1:])]
    t = table.iloc[rows]
    return {"length_m": float(t.d.sum()) if "d" in t else np.nan, **{c: float(t[c].sum()) for c in
            ("time_s", "energy_j", "falls", "stalls", "usd_time", "usd_energy", "usd_fall", "usd")}}  # fmt: skip


if __name__ == "__main__":
    model = pickle.load(open(sys.argv[1], "rb"))
    rt = rates(yaml.safe_load(open(sys.argv[2])))
    kg, out = float(sys.argv[3]), sys.argv[4]
    rock_m = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    zc, R, w0, n0, h, w = grid()
    e, idx = edges(zc, R, h, w)
    j = load_yaml("sites")["sites"]["quincy"]["jobs"]["A"]
    to_rc = lambda E, N: (int((n0 - N) // ROUTE_CELL_M), int((E - w0) // ROUTE_CELL_M))  # noqa: E731
    s, g = idx[to_rc(*j["start"])], idx[to_rc(*j["goal"])]
    tile, ref_xy, info = quincy_job("A", "least_cost")
    origin = info["en"][1] - ref_xy[1]
    half = tile.size_m / 2
    # keep the planner inside the sim corridor (the tile the robot can walk)
    rows_n = n0 - (e.b.to_numpy() // w + 0.5) * ROUTE_CELL_M
    cols_e = w0 + (e.b.to_numpy() % w + 0.5) * ROUTE_CELL_M
    inside = (np.abs(rows_n - origin[1]) < half - 4) & (cols_e - origin[0] > -2)
    chosen, by_speed = edge_costs(e, model, kg, rock_m, rt)
    chosen["d"] = e.d.to_numpy()
    big = np.where(inside, 0.0, 1e9)
    objectives = {"shortest": e.d.to_numpy(), "least_energy": chosen.energy_j.to_numpy(),
                  "fastest": chosen.time_s.to_numpy(), "least_usd": chosen.usd.to_numpy()}  # fmt: skip
    e_index = {(a, b): i for i, (a, b) in enumerate(zip(e.a, e.b))}
    paths = {k: shortest_path(e, wt + big, h * w, s, g) for k, wt in objectives.items()}
    cand = np.load("data/interim/cost/candidates.npz")
    for name in cand["names"]:
        en = cand[f"xy_{name}"] + origin
        rc = [(int((n0 - n) // ROUTE_CELL_M), int((E - w0) // ROUTE_CELL_M)) for E, n in en]
        p = [idx[r] for r in rc]
        p = [v for i, v in enumerate(p) if i == 0 or v != p[i - 1]]
        paths[f"old_{name}"] = np.array(p)
    rows, routes_xy = [], {}
    fixed08 = by_speed[0.8].assign(d=e.d.to_numpy())
    for name, p in paths.items():
        try:
            r = {"route": name, **price_path(p, e_index, chosen)}
            r08 = price_path(p, e_index, fixed08)
        except KeyError:
            print(name, "has a non-adjacent step, skipped")
            continue
        r |= {f"at08_{k}": v for k, v in r08.items() if k != "length_m"}
        zz = zc.flat[p]
        r["climb_m"] = float(np.clip(np.diff(zz), 0, None).sum())
        rows.append(r)
        rc = np.array(np.unravel_index(p, (h, w))).T
        en = np.column_stack([w0 + (rc[:, 1] + 0.5) * ROUTE_CELL_M, n0 - (rc[:, 0] + 0.5) * ROUTE_CELL_M])
        xy = en - origin
        xy[0] = (0.0, 0.0)
        routes_xy[name] = xy
    t = pd.DataFrame(rows)
    t["kwh"] = t.energy_j / 3.6e6
    t["time_min"] = t.time_s / 60
    t["at08_kwh"] = t.at08_energy_j / 3.6e6
    t["at08_time_min"] = t.at08_time_s / 60
    t.to_csv(out + "_routes.csv", index=False)
    np.savez(out + "_routes.npz", names=list(routes_xy), **{f"xy_{k}": v for k, v in routes_xy.items()})
    # maps for the figure: J/m and $/m at 0.8 m/s heading east (cell = edge to its east neighbour)
    east = e[(e.b - e.a) == 1].index
    jm = np.full(h * w, np.nan)
    jm[e.a[east]] = (by_speed[0.8].energy_j[east] / e.d[east]).to_numpy()
    um = np.full(h * w, np.nan)
    um[e.a[east]] = (chosen.usd[east] / e.d[east]).to_numpy()
    np.savez(out + "_maps.npz", j_per_m=jm.reshape(h, w), usd_per_m=um.reshape(h, w), z=zc,
             w0=w0, n0=n0, origin=origin, half=half)
    cols = ["route", "length_m", "climb_m", "time_min", "kwh", "falls", "stalls", "usd_time",
            "usd_energy", "usd_fall", "usd", "at08_usd", "at08_kwh", "at08_time_min", "at08_falls"]
    print(f"payload {kg:g} kg, rocks {rock_m:g} m")
    print(t[cols].round(3).to_string(index=False))
