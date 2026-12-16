"""The Leaper's 100-patch Quincy sweep (data/interim/quincy/01_terrain/patch_sweep.csv), redone
with the Go1: same 30 m patches, 30 s walking east, a fall resets the robot to the start after
1 s (as PlaySession did for the Leaper). Pretrained vs fine-tuned, 0 % and 40 % load.
uv run python patch_sweep_go1.py <out.csv> [workers]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pace.parallel import map_jobs
from pace.play import fetch_quincy_window

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "runs/20261114_031506_go1_finetune"


def walk(job):
    import torch

    from pace.train.go1_policy import load_actor
    from pace.train.go1_ppo import FORWARD_EVAL, make_env

    torch.set_num_threads(1)
    window, r, c, policy, load = job
    env = make_env(dict(window=window, patch=(r, c), size_m=30.0, payload_frac=load,
                        command=FORWARD_EVAL, randomize=False, noise=False, random_yaw=False,
                        start="west", max_steps=10**9))
    actor = load_actor(str(RUN / policy)).eval()
    env.reset(seed=0)
    falls, pause = 0, 0
    for _ in range(1500):  # 30 s at 50 Hz
        if pause:
            pause -= 1
            if pause == 0:
                env.place(0.0, 0.0, 0.0)  # back to the start, as the Leaper sweep did
            continue
        with torch.no_grad():
            a = actor.act(torch.as_tensor(env.observation()).unsqueeze(0))[0].numpy()
        env.step(a)
        if env.upright() < 0.3:
            falls += 1
            pause = 50
    x = float(env.data.qpos[0])
    env.close()
    return dict(row=r, col=c, policy=policy.split(".")[0], load=load, falls=falls, x_m=x)


if __name__ == "__main__":
    out = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    leaper = pd.read_csv(ROOT / "data/interim/quincy/01_terrain/patch_sweep.csv")
    w = str(fetch_quincy_window())
    jobs = [(w, int(r), int(c), p, x) for p in ("pretrained.pt", "go1_finetuned.pt")
            for x in (0.0, 0.4) for r, c in zip(leaper.row, leaper.col)]
    df = pd.DataFrame(map_jobs(walk, jobs, workers))
    df = df.merge(leaper[["row", "col", "slope_deg", "slope_p90"]], on=["row", "col"])
    df.to_csv(out, index=False)
    lp = leaper.assign(policy="leaper_stock", load=0.0)
    allr = pd.concat([lp[["policy", "load", "falls", "x_m"]], df[["policy", "load", "falls", "x_m"]]])
    s = allr.groupby(["policy", "load"]).agg(
        no_fall=("falls", lambda f: (f == 0).mean()), falls_1_2=("falls", lambda f: f.between(1, 2).mean()),
        falls_3plus=("falls", lambda f: (f >= 3).mean()), mean_falls=("falls", "mean"), mean_x_m=("x_m", "mean"))
    print(s.round(2))
