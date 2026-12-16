"""Highest clean payload on job A: best heavy-lift walker, side packs, least-cost route, noisy
seeds. uv run python hl_payload_lock.py <policy.pt> <out.csv> <kgs> <speeds> <seeds>"""
import sys

import pandas as pd

from pace.parallel import map_jobs
from pace.play import _follow_route_go1_job

if __name__ == "__main__":
    pol, out, kgs, speeds, n = sys.argv[1:6]
    kgs = [float(v) for v in kgs.split(",")]; speeds = [float(v) for v in speeds.split(",")]
    jobs = [("A", "least_cost", kg / 85.5, s, pol, 300_000, None, "go1_hl", "panniers", True, v)
            for kg in kgs for v in speeds for s in range(int(n))]
    ra = pd.DataFrame(map_jobs(_follow_route_go1_job, jobs, 14))
    ra["payload_kg"] = [round(j[2] * 85.5) for j in jobs]
    ra["clean"] = (ra.falls == 0) & (ra.stalls == 0)
    ra.to_csv(out, index=False)
    print(ra.groupby(["payload_kg", "speed_mps"]).agg(runs=("seed", "size"), time_min=("time_min", "mean"),
          falls=("falls", "mean"), stalls=("stalls", "mean"), clean=("clean", "sum")).round(2).to_string())
