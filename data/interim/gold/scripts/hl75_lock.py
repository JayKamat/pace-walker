"""75 kg job A lock-in: best heavy-lift walker, side packs, least-cost route, real seed variation
(sensor noise), forward speed sweep. uv run python hl75_lock.py <policy.pt> <out.csv> [speeds] [seeds]"""
import sys

import pandas as pd

from pace.parallel import map_jobs
from pace.play import _follow_route_go1_job

if __name__ == "__main__":
    pol, out = sys.argv[1:3]
    speeds = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "0.5,0.6,0.7,0.8").split(",")]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    kg = 75
    jobs = [("A", "least_cost", kg / 85.5, s, pol, 300_000, None, "go1_hl", "panniers", True, v)
            for v in speeds for s in range(n)]
    ra = pd.DataFrame(map_jobs(_follow_route_go1_job, jobs, 14))
    ra["payload_kg"] = kg
    ra.to_csv(out, index=False)
    g = ra.groupby("speed_mps").agg(runs=("seed", "size"), time_min=("time_min", "mean"),
                                    falls=("falls", "mean"), stalls=("stalls", "mean"),
                                    clean=("falls", lambda f: int(((f == 0) & (ra.loc[f.index, "stalls"] == 0)).sum())))
    print(g.round(2).to_string())
