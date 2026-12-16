"""2x2 labelled video from four clip_gait.py clips.
uv run python stitch_gaits.py <out.mp4> <footer> <label>=<clip.npz> x4"""
import sys
import imageio, numpy as np
from PIL import Image, ImageDraw, ImageFont

out, footer = sys.argv[1], sys.argv[2]
cells = [a.split("=", 1) for a in sys.argv[3:7]]
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19)
data = [dict(np.load(p).items()) for _, p in cells]
n = max(len(d["frames"]) for d in data)
video = []
for i in range(n):
    tiles = []
    for (label, _), d in zip(cells, data):
        j = min(i, len(d["frames"]) - 1)
        im = Image.fromarray(d["frames"][j]); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 640, 28], fill=(0, 0, 0))
        dr.text((8, 4), f"{label}   {d['xs'][j]:.1f} m   front legs {100 * float(d['front']):.0f} % of work",
                fill="white", font=font)
        if j < i and bool(d["fell"]):
            dr.text((8, 34), "FELL", fill="red", font=font)
        tiles.append(np.array(im))
    im = Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])); dr = ImageDraw.Draw(im)
    dr.text((8, 694), f"{footer}   t = {i * 0.05:4.1f} s   simulation only, PRELIMINARY", fill="yellow", font=font)
    video.append(np.array(im))
imageio.mimsave(out, video, fps=20)
imageio.imwrite(out.replace(".mp4", "_frame.png"), video[min(300, n - 1)])
