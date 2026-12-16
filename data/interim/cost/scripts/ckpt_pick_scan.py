"""Every exported checkpoint of a run on job A least-cost at one payload (noisy seeds, what-if rated torque).
uv run python ckpt_pick.py <run_dir> <kg> <speed> <seeds> <first_seed> <rated_nm> <out.csv>"""
import glob
import sys

import numpy as np
import pandas as pd

from pace.parallel import map_jobs
from pace.play import _follow_route_go1_job

if __name__ == "__main__":  # worker processes re-import this file
    run, kg, v, n, s0, rated, out = sys.argv[1:8]
    xy = np.load("data/interim/cost/candidates.npz")["xy_least_cost"]
    cks = sorted(glob.glob(f"{run}/ck_*.pt"), key=lambda p: int(p.split("_")[-1][:-3]))
    jobs = [("A", "least_cost", float(kg) / 85.5, s, ck, 300_000, None, "go1_hl", "panniers", True, float(v), xy,
             {"motor_rated_nm": float(rated), "height_scan": True}) for ck in cks for s in range(int(s0), int(s0) + int(n))]
    r = pd.DataFrame(map_jobs(_follow_route_go1_job, jobs, 14))
    r["ckpt"] = [j[4].split("/")[-1] for j in jobs]; r["clean"] = (r.falls == 0) & (r.stalls == 0)
    r.to_csv(out, index=False)
    print(r.groupby("ckpt", sort=False).agg(runs=("seed", "size"), clean=("clean", "sum"), falls=("falls", "sum"),
          stalls=("stalls", "sum"), time_min=("time_min", "mean")).to_string())
