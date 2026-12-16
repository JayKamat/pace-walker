"""Leaper vs Go1 on job A, both routes, one clock, side by side, plus title and summary cards.
uv run python leaper_vs_go1_stitch.py <clips dir> <out.mp4>"""
import sys

import imageio
import numpy as np
from matplotlib.colors import LightSource
from PIL import Image, ImageDraw, ImageFont

from pace.play import quincy_job
from pace.sim.go1 import start_x

S, out = sys.argv[1], sys.argv[2]
F = "/System/Library/Fonts/Supplemental/Arial.ttf"
FB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
f15, f18, f22, f30 = (ImageFont.truetype(F, 15), ImageFont.truetype(F, 18), ImageFont.truetype(FB, 22),
                      ImageFont.truetype(FB, 30))
W, H = 1280, 760
LEAPER, GO1 = (240, 170, 60), (90, 200, 120)
video = imageio.get_writer(out, fps=25, macro_block_size=8)  # stream frames to disk
last = None
saved = False


def card(lines, n):
    im = Image.new("RGB", (W, H), (22, 24, 30)); d = ImageDraw.Draw(im); y = 60
    for text, font, col in lines:
        d.text((50, y), text, fill=col, font=font); y += font.size + (18 if font is f30 else 10)
    for _ in range(n):
        video.append_data(np.asarray(im))


card([("Leaper vs Go1: the same job, side by side", f30, (255, 210, 60)),
      ("Job A at Quincy quarry (real lidar ground), 40 % payload, same start, same route, same clock.", f18, (230, 230, 230)),
      ("", f18, (0, 0, 0)),
      ("LEFT  Leaper (scaled, 15 kg): our earlier robot. Hand-made trot that picks settings by slope ahead.", f18, LEAPER),
      ("        Masses and 80 N·m motors were chosen by us; sprawled spider legs.", f18, (200, 200, 200)),
      ("RIGHT Unitree Go1 (12.7 kg): real robot model with published masses and 24-36 N·m motors.", f18, GO1),
      ("        PPO policy from Google DeepMind's MuJoCo Playground, fine-tuned by us on Quincy + payload.", f18, (200, 200, 200)),
      ("", f18, (0, 0, 0)),
      ("Both follow the planner's route with the same steering rule. After a fall or a 20 s stall", f18, (230, 230, 230)),
      ("the robot is stood up 1 m further along the route, and the counter goes up.", f18, (230, 230, 230)),
      ("Played at 10x real speed. Simulation only, PRELIMINARY, one run per robot per route.", f18, (180, 180, 180))], 175)


def segment(route, label):
    A = dict(np.load(f"{S}/lv_leaper_{route}.npz").items())
    B = dict(np.load(f"{S}/lv_go1_{route}.npz").items())
    tile, xy, _ = quincy_job("A", route)
    half, x0 = tile.half_m, start_x(tile)
    step = max(1, int(round(1.0 / tile.cell_m)))
    hs = LightSource(315, 45).hillshade(tile.z[::step, ::step], vert_exag=3)[::-1]
    # strip map: the corridor band around the routes
    y_lo, y_hi = -45.0, 75.0
    rows = slice(int((half - y_hi) / (2 * half) * hs.shape[0]), int((half - y_lo) / (2 * half) * hs.shape[0]))
    strip = Image.fromarray((np.dstack([hs[rows]] * 3) * 255).astype(np.uint8)).resize((W, 150))
    px = lambda p: ((p[..., 0] + x0 + half) / (2 * half) * W, (y_hi - p[..., 1]) / (y_hi - y_lo) * 150)  # noqa: E731
    ds = ImageDraw.Draw(strip)
    u, v = px(xy); ds.line(list(zip(u, v)), fill=(31, 111, 235) if route == "least_cost" else (214, 69, 65), width=3)
    n = max(len(A["frames"]), len(B["frames"]))
    for t in range(n):
        im = Image.new("RGB", (W, H), (235, 235, 235)); d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, 40), fill=(22, 24, 30))
        d.text((14, 8), f"Job A, {label}", fill=(255, 210, 60), font=f22)
        for k, (D, name, col) in enumerate(((A, "Leaper, terrain-aware trot", LEAPER), (B, "Go1, PPO fine-tuned", GO1))):
            j = min(t, len(D["frames"]) - 1)
            sec, s, length, falls, stalls = D["hud"][j]
            fr = Image.fromarray(D["frames"][j]); df = ImageDraw.Draw(fr)
            df.rectangle((0, 0, 640, 56), fill=(15, 15, 15))
            df.text((10, 4), name, fill=col, font=f22)
            arrived = bool(D["reached"]) and j == len(D["frames"]) - 1
            df.text((10, 32), f"{sec / 60:4.1f} min   {s:4.0f} / {length:.0f} m   falls {int(falls)}   stalls {int(stalls)}"
                    + ("   ARRIVED" if arrived else ""), fill=(120, 230, 120) if arrived else (235, 235, 235), font=f18)
            im.paste(fr, (k * 640, 44))
        mp = strip.copy(); dm = ImageDraw.Draw(mp)
        for D, col in ((A, LEAPER), (B, GO1)):
            j = min(t, len(D["path"]) - 1); u, v = px(D["path"][j])
            dm.ellipse((u - 8, v - 8, u + 8, v + 8), fill=col, outline="white", width=2)
        im.paste(mp, (0, 44 + 360 + 8))
        d.text((14, 44 + 360 + 8 + 150 + 12), "Overhead strip of the corridor, start on the left, goal on the right. Dots: Leaper (orange), Go1 (green).",
               fill=(40, 40, 40), font=f15)
        d.text((14, H - 30), "10x real speed  ·  40 % payload  ·  simulation only, PRELIMINARY", fill=(80, 80, 80), font=f15)
        frame_ = np.asarray(im); video.append_data(frame_); globals()['last'] = frame_
    for _ in range(50):
        video.append_data(last)


segment("least_cost", "least-cost route (393 m, planned around the quarry walls)")
segment("shortest", "shortest route (360 m, straight over a quarry wall)")
card([("Summary (PRELIMINARY, simulation only)", f30, (255, 210, 60)),
      ("Job A, means over 0 / 20 / 40 % load x 3 seeds (9 runs per row):", f18, (230, 230, 230)),
      ("   least-cost   Leaper 12.3 min, 1.0 falls, 1.9 stalls      Go1 7.9 min, 0 falls, 0 stalls", f18, (235, 235, 235)),
      ("   shortest      Leaper 15.7 min, 11.0 falls, 16.9 stalls    Go1 9.8 min, 12.7 falls, 6.2 stalls", f18, (235, 235, 235)),
      ("100 Quincy patches, 30 s east each (the Leaper's sweep, repeated):", f18, (230, 230, 230)),
      ("   no falls on   Leaper 74 (unloaded)      Go1 81 unloaded, 59 at 40 % load", f18, (235, 235, 235)),
      ("   distance       Leaper 4.8 m                 Go1 17.0 m unloaded, 15.8 m at 40 % load", f18, (235, 235, 235)),
      ("", f18, (0, 0, 0)),
      ("Go1: about 1.5x faster to the goal and 3.5x the distance on open ground, with real-robot physics.", f18, GO1),
      ("Both still fall on the shortest route's quarry wall: the planner matters for both robots.", f18, (230, 230, 230)),
      ("Leaper keeps its place as the baseline; the Go1 becomes the main walker if Henry agrees.", f18, (200, 200, 200))], 200)
video.close()
print(out)
