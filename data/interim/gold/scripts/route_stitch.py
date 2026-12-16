"""Side-by-side job A video: least-cost vs shortest route, with an overhead map of both.
uv run python route_stitch.py <least_cost.npz> <shortest.npz> <title> <out.mp4>"""
import sys

import imageio
import numpy as np
from matplotlib.colors import LightSource
from PIL import Image, ImageDraw, ImageFont

from pace.play import quincy_job
from pace.sim.go1 import start_x

a_path, b_path, title, out = sys.argv[1:5]
SPEED = sys.argv[5] if len(sys.argv) > 5 else "5x real speed"
LABEL_A = sys.argv[6] if len(sys.argv) > 6 else "Least-cost route (planned around steep ground)"
LABEL_B = sys.argv[7] if len(sys.argv) > 7 else "Shortest route (straight across)"
A, B = dict(np.load(a_path).items()), dict(np.load(b_path).items())
tile, _, _ = quincy_job("A", "least_cost")
half, cell = tile.half_m, tile.cell_m
x0 = start_x(tile)
step = max(1, int(round(1.0 / cell)))
z = tile.z[::step, ::step]
hs = LightSource(315, 45).hillshade(z, vert_exag=3)[::-1]  # north up
MAP = 360
base = Image.fromarray((np.dstack([hs] * 3) * 255).astype(np.uint8)).resize((MAP, MAP))
px = lambda p: (((p[..., 0] + x0 + half) / (2 * half)) * MAP, ((half - p[..., 1]) / (2 * half)) * MAP)  # noqa: E731
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
COL = {"A": (40, 150, 255), "B": (230, 70, 60)}
dr0 = ImageDraw.Draw(base)
for key, D in (("A", A), ("B", B)):
    u, v = px(D["route"])
    dr0.line(list(zip(u, v)), fill=COL[key], width=3)
n = max(len(A["frames"]), len(B["frames"]))
video = imageio.get_writer(out, fps=25, macro_block_size=8)  # stream frames to disk
last = None
saved = False
for t in range(n):
    tiles = []
    for key, D, name in (("A", A, LABEL_A), ("B", B, LABEL_B)):
        j = min(t, len(D["frames"]) - 1)
        sec, s, length, falls, stalls = D["hud"][j]
        im = Image.fromarray(D["frames"][j]); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 640, 52], fill=(0, 0, 0))
        dr.text((8, 4), name, fill=COL[key], font=font)
        done = j == len(D["frames"]) - 1 and t >= j
        dr.text((8, 28), f"{sec / 60:4.1f} min   {s:5.0f} of {length:.0f} m   falls {int(falls)}   stalls {int(stalls)}"
                + ("   GOAL" if done and bool(D["reached"]) else ""), fill="white", font=small)
        tiles.append(np.array(im))
    left = np.vstack(tiles)
    mp = base.copy(); dm = ImageDraw.Draw(mp)
    for key, D in (("A", A), ("B", B)):
        j = min(t, len(D["path"]) - 1)
        u, v = px(D["path"][j])
        dm.ellipse([u - 6, v - 6, u + 6, v + 6], fill=COL[key], outline="white")
    dm.rectangle([0, 0, MAP, 22], fill=(0, 0, 0)); dm.text((6, 3), "Overhead: Quincy corridor, north up", fill="white", font=small)
    right = np.vstack([np.array(mp), np.zeros((720 - MAP, MAP, 3), np.uint8)])
    frame = np.hstack([left, right])
    im = Image.fromarray(np.vstack([frame, np.zeros((36, frame.shape[1], 3), np.uint8)]))
    dr = ImageDraw.Draw(im)
    dr.text((8, 728), f"{title}   {SPEED}   simulation only, PRELIMINARY", fill="yellow", font=font)
    ImageDraw.Draw(im).multiline_text((650, 380), "Blue: least-cost route\nRed: shortest route\nDots: robot positions\n\nAfter a fall or a 20 s stall the\nrobot is stood up 1 m further on.", fill="white", font=small, spacing=6)
    frame_ = np.array(im); video.append_data(frame_); last = frame_
    if not saved and t == min(1200, n - 1):
        imageio.imwrite(out.replace('.mp4', '_frame.png'), frame_); saved = True
video.close()
print(out)
