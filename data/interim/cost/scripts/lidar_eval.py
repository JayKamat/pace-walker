"""Blind vs lidar-aware heavy carrier: job A trips (scan noise on) and held-out rocky patches.
uv run python lidar_eval.py <blind.pt> <lidar.pt> <out_prefix> <trips> [kgs]"""
import sys

import numpy as np
import pandas as pd

from pace.parallel import map_jobs
from pace.play import _follow_route_go1_job, fetch_quincy_window
from pace.train.go1_ppo import FORWARD_EVAL, _eval_job, quincy_tiles

if __name__ == "__main__":
    blind, lidar, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    kgs = [float(v) for v in (sys.argv[5] if len(sys.argv) > 5 else "90,100").split(",")]
    walkers = {"blind": (blind, False), "lidar": (lidar, True)}
    xy = np.load("data/interim/cost/candidates.npz")["xy_least_cost"]
    jobs, keys = [], []
    for name, (pol, scan) in walkers.items():
        for kg in kgs:
            for s in range(800, 800 + n):
                jobs.append(("A", "least_cost", kg / 85.5, s, pol, 300_000, None, "go1_hl", "panniers", True,
                             0.8, xy, {"motor_rated_nm": 174.0, "height_scan": scan}))
                keys.append((name, kg))
    r = pd.DataFrame(map_jobs(_follow_route_go1_job, jobs, 14))
    r["walker"] = [k[0] for k in keys]; r["payload_kg"] = [k[1] for k in keys]
    r["clean"] = (r.falls == 0) & (r.stalls == 0)
    r.to_csv(out + "_jobA.csv", index=False)
    print(r.groupby(["walker", "payload_kg"]).agg(trips=("seed", "size"), clean=("clean", "mean"),
          falls=("falls", "mean"), time_min=("time_min", "mean")).round(3).to_string())
    W = str(fetch_quincy_window()); P = quincy_tiles(W, 60, 20.0, seed=9090, max_p90_deg=30.0)
    pj, pk = [], []
    for name, (pol, scan) in walkers.items():
        for rocks in (None, dict(per_m2=0.3, max_height_m=0.15, cluster=6), dict(per_m2=0.5, max_height_m=0.2, cluster=6)):
            for kg in kgs:
                for i, p in enumerate(P):
                    spec = dict(robot="go1_hl_cool", payload_layout="panniers", window=W, patch=p, size_m=20.0,
                                payload_frac=kg / 85.5, command=FORWARD_EVAL, randomize=False, noise=True,
                                random_yaw=False, start="west", max_steps=1000, height_scan=scan,
                                rocks=None if rocks is None else {**rocks, "seed": 9000 + i})
                    pj.append((pol, spec, i, 1000))
                    pk.append((name, "none" if rocks is None else f"{rocks['max_height_m']:g} m x {rocks['per_m2']:g}/m2", kg))
    res = map_jobs(_eval_job, pj, 14)
    pt = pd.DataFrame([dict(walker=a, rocks=b, payload_kg=c, fell=f[0], dist=f[1]) for (a, b, c), f in zip(pk, res)])
    pt.to_csv(out + "_patches.csv", index=False)
    print(pt.groupby(["rocks", "payload_kg", "walker"]).fell.mean().unstack("walker").round(3).to_string())
