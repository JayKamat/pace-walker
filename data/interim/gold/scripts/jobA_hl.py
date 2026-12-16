"""Job A with the heavy-lift Go1: both routes x 0 / 25 / 50 kg x 3 seeds.
uv run python jobA_xl.py <policy.pt> <out.csv>"""
import sys

import pandas as pd

from pace.parallel import map_jobs
from pace.play import _follow_route_go1_job

if __name__ == "__main__":
    policy, out = sys.argv[1], sys.argv[2]
    jobs = [("A", r, kg / 85.5, s, policy, 300_000, None, "go1_hl")
            for r in ("least_cost", "shortest") for kg in (0, 50, 75) for s in range(3)]
    df = pd.DataFrame(map_jobs(_follow_route_go1_job, jobs, 14))
    df["payload_kg"] = (df.load_frac * 85.5).round()
    df.to_csv(out, index=False)
    cols = ["reached", "time_min", "falls", "stalls", "unaided_frac"]
    print(df.groupby(["route", "payload_kg"])[cols].mean().round(2).to_string())
