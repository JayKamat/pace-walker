"""Mechanical energy per metre and speed for Go1 sizes x payloads, flat and Quincy (simulation).
uv run python energy_ladder.py <policy.pt> <out.csv>"""
import sys

import pandas as pd

from pace.parallel import map_jobs
from pace.play import fetch_quincy_window
from pace.train.go1_ppo import quincy_tiles


def job(args):
    import torch

    from pace.registry import ROBOTS, WALKERS
    from pace.sim.episode import run_episode
    from pace.sim.heightfield import grid_patch
    import numpy as np

    torch.set_num_threads(1)
    pol, s, frac, window, patch, seed = args
    kw = dict(scale=s, command=(0.8, 0.0, 0.0))
    if patch is not None:
        d = np.load(window)
        kw["terrain"] = grid_patch(d["z"], float(d["cell_m"]), patch[0], patch[1], 20.0, site="quincy")
    env, info = ROBOTS.get("go1")(frac, **kw)
    w = WALKERS.get("go1_ppo")(env, pol)
    r = run_episode(env, w, seed, 750)  # 15 s
    env.close()
    return dict(scale=s, robot_kg=info.total_mass_kg, payload_kg=frac * info.total_mass_kg,
                ground="flat" if patch is None else "quincy", fell=r.fell, dist_m=r.distance_m,
                time_s=r.t_end_s, energy_J=r.energy_J)


if __name__ == "__main__":
    pol, out = sys.argv[1], sys.argv[2]
    W = str(fetch_quincy_window())
    P = quincy_tiles(W, 12, 20.0, seed=4242, max_p90_deg=30.0)
    jobs = [(pol, s, f, W, p, i) for s in (1.0, 1.6, 2.0) for f in (0.0, 0.5, 1.0)
            for i, p in enumerate([None, None, None] + P)]
    df = pd.DataFrame(map_jobs(job, jobs, 14))
    df.to_csv(out, index=False)
    ok = df[~df.fell & (df.dist_m > 3)]
    t = ok.groupby(["scale", "payload_kg", "ground"]).apply(
        lambda g: pd.Series({"robot_kg": g.robot_kg.iloc[0], "J_per_m": g.energy_J.sum() / g.dist_m.sum(),
                             "speed": g.dist_m.sum() / g.time_s.sum(), "n": len(g)}))
    print(t.round(2).to_string())
