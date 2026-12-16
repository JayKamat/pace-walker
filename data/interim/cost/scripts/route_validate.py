"""Walk the priced job A routes with the lidar heavy carrier and measure what they cost
(SIMULATION ONLY, HYPOTHETICAL robot): battery energy by part (PowerLogger), time, falls, stalls.
uv run python route_validate.py <routes.npz> <names,..> <payload_kg> <seeds> <out.csv> [speed] [workers]"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "data/interim/cost/scripts")
from power_model import PowerLogger  # noqa: E402

POLICY = "runs/20261116_001412_go1_finetune/go1_lidar_best.pt"


def job(a):
    from pace.play import follow_route_go1

    name, xy, kg, seed, v = a
    r = follow_route_go1("A", "least_cost", kg / 85.5, seed, POLICY, 300_000, None, "go1_hl", "panniers",
                         True, v, xy, {"motor_rated_nm": 174.0, "height_scan": True}, PowerLogger())
    return {"candidate": name, "payload_kg": kg, **{k: v for k, v in r.items() if k not in ("on_step", "events")},
            **r["on_step"]}


if __name__ == "__main__":
    from pace.parallel import map_jobs

    R = np.load(sys.argv[1])
    names, kg, n, out = sys.argv[2].split(","), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    v = float(sys.argv[6]) if len(sys.argv) > 6 else 0.8
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 13
    jobs = [(nm, R[f"xy_{nm}"], kg, 800 + s, v) for nm in names for s in range(n)]
    r = pd.DataFrame(map_jobs(job, jobs, workers))
    r["clean"] = (r.falls == 0) & (r.stalls == 0)
    r.to_csv(out, index=False)
    print(r.groupby("candidate").agg(trips=("seed", "size"), clean=("clean", "mean"), falls=("falls", "mean"),
          stalls=("stalls", "mean"), time_min=("time_min", "mean"), kwh=("E_electric", lambda e: e.mean() / 3.6e6),
          route_m=("route_m", "first")).round(3).to_string())
