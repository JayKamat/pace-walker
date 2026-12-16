"""Load placement study on the heavy-lift Go1: layouts x 50 / 75 kg on 40 held-out patches (20 s)
and job A both routes (2 seeds). uv run python layout_eval.py <policy.pt> <out_prefix>"""
import sys

import pandas as pd

from pace.parallel import map_jobs
from pace.play import _follow_route_go1_job, fetch_quincy_window
from pace.train.go1_ppo import FORWARD_EVAL, _eval_job, quincy_tiles

LAYOUTS = ("top", "panniers", "top_front", "top_high")
KG = (50, 75)
ROBOT_KG = 85.5

if __name__ == "__main__":
    pol, out = sys.argv[1], sys.argv[2]
    W = str(fetch_quincy_window())
    P = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)
    jobs, keys = [], []
    for lay in LAYOUTS:
        for kg in KG:
            for i, p in enumerate(P):
                jobs.append((pol, dict(robot="go1_hl", window=W, patch=p, size_m=20.0, payload_frac=kg / ROBOT_KG,
                                       payload_layout=lay, command=FORWARD_EVAL, randomize=False, noise=False,
                                       random_yaw=False, start="west", max_steps=1000), i, 1000))
                keys.append((lay, kg))
    res = map_jobs(_eval_job, jobs, 14)
    pat = pd.DataFrame([dict(layout=l, payload_kg=k, fell=r[0], dist=r[1]) for (l, k), r in zip(keys, res)])
    pat.to_csv(out + "_patches.csv", index=False)
    routes = [("A", r, kg / ROBOT_KG, s, pol, 300_000, None, "go1_hl", lay)
              for lay in LAYOUTS for r in ("least_cost", "shortest") for kg in KG for s in range(2)]
    ra = pd.DataFrame(map_jobs(_follow_route_go1_job, routes, 14))
    ra["layout"] = [j[8] for j in routes]; ra["payload_kg"] = [round(j[2] * ROBOT_KG) for j in routes]
    ra.to_csv(out + "_jobA.csv", index=False)
    print(pat.groupby(["payload_kg", "layout"]).agg(fell=("fell", "mean"), dist=("dist", "mean")).round(2).unstack("payload_kg").to_string())
    print(ra.groupby(["route", "payload_kg", "layout"]).agg(time_min=("time_min", "mean"), falls=("falls", "mean"), stalls=("stalls", "mean")).round(1).to_string())
