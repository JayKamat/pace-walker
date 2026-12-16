"""One walker checkpoint on flat ground and on a held-out Quincy patch (10 s each), rendered.
uv run python stages_clip.py <robot> <checkpoint.pt> <load> <label> <out.npz>
Frames are small (480x270) and saved compressed, so a stages video never holds much in memory."""
import os
import sys

os.environ["MUJOCO_GL"] = "glfw"
import numpy as np
import torch

from pace.play import fetch_quincy_window
from pace.train.go1_policy import load_actor
from pace.train.go1_ppo import FORWARD_EVAL, make_env, quincy_tiles

robot, ckpt, load, label, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
W = fetch_quincy_window()
patch = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)[0]
actor = load_actor(ckpt).eval()
frames, info = [], []
for ground, p in (("flat", None), ("quincy", patch)):
    env = make_env(dict(robot=robot, window=str(W), patch=p, size_m=20.0, payload_frac=load,
                        command=FORWARD_EVAL, randomize=False, noise=False, random_yaw=False,
                        start="west", max_steps=10**9, visual=True))
    env._size = (270, 480)
    env.reset(seed=0)
    x0, fell_at = float(env.data.qpos[0]), None
    for k in range(500):  # 10 s
        with torch.no_grad():
            a = actor.act(torch.as_tensor(env.observation()).unsqueeze(0))[0].numpy()
        env.step(a)
        if fell_at is None and env.upright() < 0.3:
            fell_at = k * env.dt
        if k % 2 == 0:
            frames.append(env.render()); info.append((ground, float(env.data.qpos[0]) - x0, fell_at is not None))
        if fell_at is not None and k * env.dt > fell_at + 1.0:  # hold the fallen pose
            frames += [frames[-1]] * (250 - len([i for i in info if i[0] == ground]))
            info += [info[-1]] * (len(frames) - len(info))
            break
    env.close()
np.savez_compressed(out, frames=np.array(frames), info=np.array(info, dtype=object), label=label)
print(label, [(g, round(d, 1), f) for g, d, f in (info[249], info[-1])])
