"""One walker on a held-out Quincy patch with a load; frames + distance + fall to an .npz.
uv run python progression_clip.py <stock|sac|go1_pre|go1_ft> <load> <patch index> <out.npz> [seconds]
One process per clip (macOS: one MuJoCo renderer per process)."""
import os
import sys

os.environ["MUJOCO_GL"] = "glfw"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "sac", "scripts"))
from pathlib import Path

import numpy as np

from pace.play import fetch_quincy_window
from pace.sim.heightfield import grid_patch
from pace.train.go1_ppo import FORWARD_EVAL, make_env, quincy_tiles

ROOT = Path(__file__).resolve().parents[4]
kind, load, idx, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
seconds = float(sys.argv[5]) if len(sys.argv) > 5 else 20.0
W = fetch_quincy_window()
patch = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)[idx]
frames, xs, fell = [], [], False
if kind.startswith("go1"):
    import torch

    from pace.train.go1_policy import load_actor

    run = ROOT / "runs/20261114_031506_go1_finetune"
    actor = load_actor(str(run / ("pretrained.pt" if kind == "go1_pre" else "go1_finetuned.pt"))).eval()
    env = make_env(dict(window=str(W), patch=patch, size_m=20.0, payload_frac=load, command=FORWARD_EVAL,
                        randomize=False, noise=False, random_yaw=False, start="west", max_steps=10**9))
    env.reset(seed=idx)
    x0 = float(env.data.qpos[0])
    after = 0
    for k in range(int(seconds / env.dt)):
        with torch.no_grad():
            a = actor.act(torch.as_tensor(env.observation()).unsqueeze(0))[0].numpy()
        env.step(a)
        if env.upright() < 0.3:
            fell = True
        if k % 2 == 0:
            frames.append(env.render()); xs.append(float(env.data.qpos[0]) - x0)
        after += fell
        if after > 4:  # just after the fall: hold that frame (only the feet collide in this model)
            break
    n = int(seconds * 25)
    frames += [frames[-1]] * (n - len(frames)); xs += [xs[-1]] * (n - len(xs))
else:
    from pace.gait.cpg_check import _render_following_torso

    d = np.load(W)
    tile = grid_patch(d["z"], float(d["cell_m"]), patch[0], patch[1], 20.0, site="quincy")
    kw = dict(render_mode="rgb_array", width=640, height=360, terrain=tile, max_episode_steps=10**9,
              default_camera_config={"distance": 2.6, "elevation": -15.0, "azimuth": 120.0})
    if kind == "sac":
        from gaits import GaitEnv
        from pace.train.sac import SacWalker

        g = GaitEnv("leaper_phys", [load], "trot", **kw)
        g.reset(seed=idx, options={"load": load})
        env = g.env
        pol = SacWalker(env, ROOT / "runs/gaits_300000/trot_seed0/checkpoint.pt")
        step = lambda: g.step(pol.act())[2]  # noqa: E731
    else:
        from pace.registry import ROBOTS, WALKERS

        env, _ = ROBOTS.get("leaper_phys")(load, **kw)
        env.reset(seed=idx)
        w = WALKERS.get("cpg")(env, "medium")

        def step():
            term = env.step(w.act())[2]
            w.advance()
            return term
    u = env.unwrapped
    x0 = float(u.data.qpos[0])
    for k in range(int(seconds / u.dt)):  # Leaper control step is 0.05 s: render every step
        frames.append(_render_following_torso(env)); xs.append(float(u.data.qpos[0]) - x0)
        if not fell and step():
            fell = True
            break
    frames += [frames[-1]] * (int(seconds / u.dt) - len(frames)); xs += [xs[-1]] * (int(seconds / u.dt) - len(xs))
    # Leaper frames are 20 per second; resample to 25 to match the Go1 clips
    idx25 = np.minimum((np.arange(int(seconds * 25)) * 20 / 25).astype(int), len(frames) - 1)
    frames, xs = [frames[i] for i in idx25], [xs[i] for i in idx25]
np.savez_compressed(out, frames=np.array(frames), xs=np.array(xs), fell=fell)
print(kind, load, "patch", idx, "walked", round(xs[-1], 2), "m", "FELL" if fell else "ok")
