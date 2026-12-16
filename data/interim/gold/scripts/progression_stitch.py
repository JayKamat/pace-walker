"""2x2 progression video from the four progression_clip.py clips. uv run python progression_stitch.py <clips dir> <out.mp4>"""
import sys

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

S, out = sys.argv[1], sys.argv[2]
CELLS = [("stock", "1. Leaper, hand-made trot (stock ARC-RL)"), ("sac", "2. Leaper, trot + SAC (ours, laptop)"),
         ("go1_pre", "3. Go1, PPO policy (Google DeepMind, GPU)"), ("go1_ft", "4. Go1, PPO fine-tuned on Quincy + load (ours)")]
f1 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19)
data = [dict(np.load(f"{S}/pr_{k}.npz").items()) for k, _ in CELLS]
n = max(len(d["frames"]) for d in data)
video = []
for t in range(n):
    tiles = []
    for (k, label), d in zip(CELLS, data, strict=True):
        j = min(t, len(d["frames"]) - 1)
        im = Image.fromarray(d["frames"][j]); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 640, 28], fill=(0, 0, 0))
        dr.text((8, 4), f"{label}   {max(0.0, float(np.max(d['xs'][: j + 1]))):.1f} m", fill="white", font=f1)
        if bool(d["fell"]) and j >= int(np.argmax(d["xs"] == d["xs"][-1])) and t > 10:
            dr.text((8, 34), "FELL", fill="red", font=f1)
        tiles.append(np.array(im))
    frame = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    im = Image.fromarray(np.vstack([frame, np.zeros((40, frame.shape[1], 3), np.uint8)])); dr = ImageDraw.Draw(im)
    dr.text((8, frame.shape[0] + 9), f"Same held-out Quincy lidar patch, 40 % payload (orange box), walking east.   "
            f"t = {t / 25:4.1f} s   simulation only, PRELIMINARY", fill="yellow", font=f1)
    video.append(np.array(im))
imageio.mimsave(out, video, fps=25, macro_block_size=8)
imageio.imwrite(out.replace(".mp4", "_frame.png"), video[min(200, n - 1)])
