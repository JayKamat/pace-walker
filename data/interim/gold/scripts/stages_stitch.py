"""Grid video: one row per stage (flat | Quincy), streamed to disk.
uv run python stages_stitch.py <out.mp4> <title> <clip.npz> ..."""
import sys

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

out, title, clips = sys.argv[1], sys.argv[2], sys.argv[3:]
F = "/System/Library/Fonts/Supplemental/Arial.ttf"
f15, f18 = ImageFont.truetype(F, 15), ImageFont.truetype(F, 18)
data = [dict(np.load(c, allow_pickle=True).items()) for c in clips]
w = imageio.get_writer(out, fps=25, macro_block_size=8)
for t in range(250):
    rows = []
    for d in data:
        tiles = []
        for g in range(2):
            j = g * 250 + t
            im = Image.fromarray(d["frames"][j]); dr = ImageDraw.Draw(im)
            ground, dist, fell = d["info"][j]
            dr.rectangle((0, 0, 480, 22), fill=(0, 0, 0))
            dr.text((6, 3), f"{'flat ground' if ground == 'flat' else 'Quincy lidar patch'}   {dist:5.1f} m"
                    + ("   FELL" if fell else ""), fill=(255, 90, 90) if fell else (255, 255, 255), font=f15)
            tiles.append(np.asarray(im))
        label = Image.new("RGB", (240, 270), (25, 25, 30)); dl = ImageDraw.Draw(label)
        dl.multiline_text((10, 110), str(d["label"]).replace(", ", ",\n").replace(": ", ":\n"), fill=(255, 210, 60), font=f18, spacing=6)
        rows.append(np.hstack([np.asarray(label), *tiles]))
    frame = np.vstack(rows)
    im = Image.fromarray(np.vstack([frame, np.zeros((34, frame.shape[1], 3), np.uint8)])); dr = ImageDraw.Draw(im)
    dr.text((8, frame.shape[0] + 8), f"{title}   t = {t / 25:4.1f} s   real speed, simulation only", fill=(255, 210, 60), font=f15)
    w.append_data(np.asarray(im))
w.close()
