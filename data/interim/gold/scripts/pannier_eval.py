"""Heavy-lift Go1 with side packs: the top-box walker vs the side-pack-trained walker.
40 held-out patches (20 s) and job A (3 seeds) at 50 / 75 kg. uv run python pannier_eval.py <top.pt> <pannier.pt> <out_prefix>"""
import sys

import pandas as pd

from pace.parallel import map_jobs
from pace.play import _follow_route_go1_job, fetch_quincy_window
from pace.train.go1_ppo import FORWARD_EVAL, _eval_job, quincy_tiles

if __name__ == "__main__":
    top, pan, out = sys.argv[1:4]
    W = str(fetch_quincy_window()); P = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)
    pols = {"top-box walker": top, "side-pack walker": pan}
    jobs, keys = [], []
    for name, pol in pols.items():
        for kg in (50, 75, 100):
            for i, p in enumerate(P):
                jobs.append((pol, dict(robot="go1_hl", payload_layout="panniers", window=W, patch=p, size_m=20.0,
                                       payload_frac=kg / 85.5, command=FORWARD_EVAL, randomize=False, noise=False,
                                       random_yaw=False, start="west", max_steps=1000), i, 1000))
                keys.append((name, kg))
    res = map_jobs(_eval_job, jobs, 14)
    pat = pd.DataFrame([dict(walker=n, payload_kg=k, fell=r[0], dist=r[1]) for (n, k), r in zip(keys, res)])
    pat.to_csv(out + "_patches.csv", index=False)
    routes = [("A", r, kg / 85.5, s, pol, 300_000, None, "go1_hl", "panniers")
              for name, pol in pols.items() for r in ("least_cost", "shortest") for kg in (50, 75) for s in range(3)]
    ra = pd.DataFrame(map_jobs(_follow_route_go1_job, routes, 14))
    ra["walker"] = [n for n in pols for _ in range(12)]; ra["payload_kg"] = [round(j[2] * 85.5) for j in routes]
    ra.to_csv(out + "_jobA.csv", index=False)
    print(pat.groupby(["payload_kg", "walker"]).agg(fell=("fell", "mean"), dist=("dist", "mean")).round(2).unstack("walker").to_string())
    print(ra.groupby(["route", "payload_kg", "walker"]).agg(time_min=("time_min", "mean"), falls=("falls", "mean"), stalls=("stalls", "mean")).round(1).to_string())
