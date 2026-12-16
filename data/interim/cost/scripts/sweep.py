"""Walk every candidate route x payload x speed x seed with the best heavy-lift walker (side
packs, sensor noise). uv run python sweep.py <candidates.npz> <policy.pt> <out.csv> <kgs> <speeds> <seeds> [first_seed] [routes] [rated_nm]
[reflex]
rated_nm: what-if continuous (rated) motor torque, e.g. 175 for a better-cooled X15-class joint."""
import os
import sys

import numpy as np
import pandas as pd

from pace.parallel import map_jobs
from pace.play import _follow_route_go1_job

if __name__ == "__main__":
    cand, pol, out, kgs, speeds, n = sys.argv[1:7]
    c = np.load(cand)
    names = [str(x) for x in c["names"]]
    s0 = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    if len(sys.argv) > 8:
        names = [x for x in names if x in sys.argv[8].split(",")]
    kgs = [float(v) for v in kgs.split(",")]; speeds = [float(v) for v in speeds.split(",")]
    rk = {"motor_rated_nm": float(sys.argv[9])} if len(sys.argv) > 9 and float(sys.argv[9]) > 0 else None
    rf = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
    jobs, keys = [], []
    for name in names:
        for kg in kgs:
            for v in speeds:
                for s in range(s0, s0 + int(n)):
                    jobs.append(("A", "least_cost", kg / 85.5, s, pol, 300_000, None, "go1_hl", os.environ.get("LAYOUT", "panniers"),
                                 True, v, c[f"xy_{name}"], rk))  # layout: LAYOUT env var
                    keys.append((name, kg))
    ra = pd.DataFrame(map_jobs(_follow_route_go1_job, jobs, 14))
    ra["candidate"] = [k[0] for k in keys]; ra["payload_kg"] = [k[1] for k in keys]
    ra["clean"] = (ra.falls == 0) & (ra.stalls == 0)
    ra.to_csv(out, index=False)
    print(ra.groupby(["candidate", "payload_kg", "speed_mps"]).agg(time_min=("time_min", "mean"),
          falls=("falls", "mean"), stalls=("stalls", "mean"), clean=("clean", "sum"),
          kj=("energy_j", lambda e: e.mean() / 1000)).round(2).to_string())
