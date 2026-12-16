"""Size ladder: the same walker on Go1s scaled 1.0 / 1.3 / 1.6 / 2.0, payload 0-150 % of body
mass, 40 held-out Quincy patches, 20 s at 0.8 m/s. uv run python size_ladder.py <policy.pt> <out.csv>"""
import sys

import pandas as pd

from pace.parallel import map_jobs
from pace.play import fetch_quincy_window
from pace.train.go1_ppo import FORWARD_EVAL, _eval_job, quincy_tiles

if __name__ == "__main__":
    policy, out = sys.argv[1], sys.argv[2]
    W = str(fetch_quincy_window())
    P = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)
    scales, fracs = (1.0, 1.3, 1.6, 2.0), (0.0, 0.5, 1.0, 1.5)
    jobs, keys = [], []
    for s in scales:
        for f in fracs:
            for i, p in enumerate(P):
                jobs.append((policy, dict(robot="go1", scale=s, window=W, patch=p, size_m=20.0, payload_frac=f,
                                          command=FORWARD_EVAL, randomize=False, noise=False, random_yaw=False,
                                          start="west", max_steps=1000), i, 1000))
                keys.append((s, f))
    res = map_jobs(_eval_job, jobs, 14)
    df = pd.DataFrame([dict(scale=s, robot_kg=12.743 * s**3, load_frac=f, payload_kg=f * 12.743 * s**3,
                            fell=r[0], distance_m=r[1]) for (s, f), r in zip(keys, res)])
    df.to_csv(out, index=False)
    t = df.groupby(["scale", "load_frac"]).agg(robot_kg=("robot_kg", "first"), payload_kg=("payload_kg", "first"),
                                               fell=("fell", "mean"), distance_m=("distance_m", "mean")).round(2)
    print(t.to_string())
