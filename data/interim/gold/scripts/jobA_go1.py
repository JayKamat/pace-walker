"""Job A with a Go1 policy: both routes x 0/20/40 % load x 3 seeds.
uv run python jobA_go1.py <policy: pretrained | path.pt> <out.csv> [workers]"""
import sys

import pandas as pd

from pace.parallel import map_jobs
from pace.play import _follow_route_go1_job

if __name__ == "__main__":
    policy, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    jobs = [("A", r, x, s, policy) for r in ("least_cost", "shortest") for x in (0.0, 0.2, 0.4)
            for s in range(3)]
    df = pd.DataFrame(map_jobs(_follow_route_go1_job, jobs, workers))
    df.to_csv(out, index=False)
    cols = ["reached", "time_min", "falls", "stalls", "unaided_frac"]
    print(df.groupby(["route", "load_frac"])[cols].mean().round(2))
    print(df.groupby("route")[cols].mean().round(2))
