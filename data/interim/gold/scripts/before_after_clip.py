"""Side-by-side clip: pretrained vs fine-tuned Go1 on the same held-out Quincy patch and load.
uv run python before_after_clip.py <run dir> <load> <out.mp4> [patch index]"""
import os
import sys

os.environ["MUJOCO_GL"] = "glfw"
from pathlib import Path

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pace.train.go1_policy import load_actor
from pace.play import fetch_quincy_window
from pace.train.go1_ppo import FORWARD_EVAL, make_env, quincy_tiles

W = fetch_quincy_window()
run, load, out = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
idx = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 1]
patches = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19)
rows = []
for i in idx:
    tiles = []
    for name, ck in (("Pretrained (Playground)", "pretrained.pt"), ("Fine-tuned on Quincy + payload", "go1_finetuned.pt")):
        env = make_env(dict(window=str(W), patch=patches[i], size_m=20.0, payload_frac=load, command=FORWARD_EVAL,
                            randomize=False, noise=False, random_yaw=False, start="west", max_steps=500))
        actor = load_actor(str(run / ck)).eval()
        env.reset(seed=i)
        x0, frames, fell = float(env.data.qpos[0]), [], False
        for k in range(500):
            with torch.no_grad():
                a = actor.act(torch.as_tensor(env.observation()).unsqueeze(0))[0].numpy()
            _, _, term, trunc, _ = env.step(a)
            if k % 2 == 0:
                im = Image.fromarray(env.render()); dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, 640, 28], fill=(0, 0, 0))
                dr.text((8, 4), f"{name}, {100 * load:.0f} % load   {float(env.data.qpos[0]) - x0:.1f} m",
                        fill="white", font=font)
                if fell or env.upright() < 0.3:
                    fell = True
                    dr.text((8, 34), "FELL", fill="red", font=font)
                frames.append(np.array(im))
            if term or trunc:
                break
        env.close()
        tiles.append(frames)
    rows.append(tiles)
n = max(len(f) for r in rows for f in r)
pad = lambda f: f + [f[-1]] * (n - len(f))  # noqa: E731
video = []
for t in range(n):
    frame = np.vstack([np.hstack([pad(f)[t] for f in r]) for r in rows])
    im = Image.fromarray(np.vstack([frame, np.zeros((36, frame.shape[1], 3), np.uint8)]))
    ImageDraw.Draw(im).text((8, frame.shape[0] + 8), f"Held-out Quincy patches, forward 0.8 m/s.  t = {t * 0.04:4.1f} s   simulation only, PRELIMINARY",
                            fill="yellow", font=font)
    video.append(np.array(im))
imageio.mimsave(out, video, fps=25, macro_block_size=8)
imageio.imwrite(out.replace(".mp4", "_frame.png"), video[min(250, n - 1)])
