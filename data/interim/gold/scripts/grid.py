"""3x3 video: rows = terrain, columns = payload. uv run python grid.py <clips dir> <out.mp4>"""
import json, sys
import imageio, numpy as np
from PIL import Image, ImageDraw, ImageFont

S, out = sys.argv[1], sys.argv[2]
ROWS = [("flat", "Flat"), ("rough", "Playground rough"), ("quincy", "Real Quincy lidar")]
COLS = ["0", "0.2", "0.4"]
f1 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19)
clips = {(r, c): np.load(f"{S}/g_{r}_{c}.npz") for r, _ in ROWS for c in COLS}
clips = {k: (v["frames"], v["xs"], json.loads(str(v["info"]))) for k, v in clips.items()}
n = max(len(f) for f, _, _ in clips.values())
video = []
for i in range(n):
    rows = []
    for r, rname in ROWS:
        tiles = []
        for c in COLS:
            fr, xs, info = clips[(r, c)]; j = min(i, len(fr) - 1)
            im = Image.fromarray(fr[j]); dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 640, 28], fill=(0, 0, 0))
            dr.text((8, 4), f"{rname}, {100 * float(c):.0f} % load ({info['payload_kg']:.1f} kg)   {xs[j]:.1f} m",
                    fill="white", font=f1)
            if j < i and info["fell"]:
                dr.text((8, 34), "FELL", fill="red", font=f1)
            tiles.append(np.array(im))
        rows.append(np.hstack(tiles))
    im = Image.fromarray(np.vstack(rows + [np.zeros((40, 1920, 3), np.uint8)])); dr = ImageDraw.Draw(im)
    dr.text((10, 1090), f"Unitree Go1, PPO policy trained by MuJoCo Playground (GPU), run on the Mac CPU. Command 0.8 m/s forward.   "
            f"t = {i * 0.04:4.1f} s   simulation only, PRELIMINARY", fill="yellow", font=f1)
    video.append(np.array(im))
imageio.mimsave(out, video, fps=25, macro_block_size=8)
imageio.imwrite(out.replace(".mp4", "_frame.png"), video[min(150, n - 1)])
