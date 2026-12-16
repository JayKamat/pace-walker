"""The Leaper's 100-patch Quincy sweep with made-up rocks on vs off, for one robot and payload.
30 m patches, 30 s walking east, a fall resets to the start after 1 s.
uv run python rock_sweep.py <robot> <payload_kg> <robot_kg> <policy.pt> <out.csv>"""
import sys
from pathlib import Path

import pandas as pd

from pace.parallel import map_jobs
from pace.play import fetch_quincy_window

ROOT = Path(__file__).resolve().parents[4]
ROCKS = dict(per_m2=0.3, max_height_m=0.12)


def walk(job):
    import torch

    from pace.train.go1_policy import load_actor
    from pace.train.go1_ppo import FORWARD_EVAL, make_env

    torch.set_num_threads(1)
    window, r, c, robot, frac, policy, rocks = job
    spec = dict(robot=robot, window=window, patch=(r, c), size_m=30.0, payload_frac=frac,
                command=FORWARD_EVAL, randomize=False, noise=False, random_yaw=False,
                start="west", max_steps=10**9)
    if rocks:
        spec["rocks"] = dict(ROCKS, seed=r * 1000 + c)
    env = make_env(spec)
    env.rest_start = True
    actor = load_actor(policy).eval()
    env.reset(seed=0)
    falls, pause = 0, 0
    for _ in range(1500):
        if pause:
            pause -= 1
            if pause == 0:
                env.place(0.0, 0.0, 0.0)
            continue
        with torch.no_grad():
            a = actor.act(torch.as_tensor(env.observation()).unsqueeze(0))[0].numpy()
        env.step(a)
        if env.upright() < 0.3:
            falls += 1
            pause = 50
    x = float(env.data.qpos[0])
    env.close()
    return dict(row=r, col=c, rocks=rocks, falls=falls, x_m=x)


if __name__ == "__main__":
    robot, kg, robot_kg, policy, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
    leaper = pd.read_csv(ROOT / "data/interim/quincy/01_terrain/patch_sweep.csv")
    w = str(fetch_quincy_window())
    jobs = [(w, int(r), int(c), robot, kg / robot_kg, policy, rk) for rk in (False, True)
            for r, c in zip(leaper.row, leaper.col)]
    df = pd.DataFrame(map_jobs(walk, jobs, 12)).merge(leaper[["row", "col", "slope_p90"]], on=["row", "col"])
    df.to_csv(out, index=False)
    print(df.groupby("rocks").agg(no_fall=("falls", lambda f: (f == 0).mean()), falls=("falls", "mean"),
                                  x_m=("x_m", "mean")).round(2))
