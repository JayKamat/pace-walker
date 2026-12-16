"""Whole job A route, two control modes side by side on one clock, sped up (simulation only).
usage: side_by_side_modes.py <route> <out.mp4> <speedup> <left_mode> <right_mode>
modes: stock, balance, terrain_gait"""
import sys, math, json, numpy as np, mujoco, imageio
from PIL import Image, ImageDraw, ImageFont
from pace.play import PlaySession, quincy_job, draw_route, route_points_3d, torso_yaw, nose_up
from pace.sim.model import start_xy
route, out = sys.argv[1], sys.argv[2]; SPEED = int(sys.argv[3]); MODES = (sys.argv[4], sys.argv[5])
LABEL = {"stock": "STOCK TROT", "balance": "BALANCE REFLEX", "terrain_gait": "TERRAIN-AWARE GAIT"}
FPS = 20; STRIDE = SPEED  # control steps are 0.05 s: 20 fps x stride = speed-up
tile, xy, info = quincy_job("A", route); x0 = start_xy(tile)[0]
runs = {}
for bal in (False, True):
    mode = MODES[int(bal)]
    s = PlaySession("medium", robot="leaper_phys", terrain=tile, route=xy, balance=mode == "balance", terrain_gait=mode == "terrain_gait")
    Q, D, F, S, M, A, G = [], [], [], [], [], [], []; k = 0
    while k < 120000 and not s.route.done:
        s.step(); k += 1
        Q.append(s.data.qpos.copy()); D.append(float(s.route.progress * s.route.length_m)); F.append(s.falls); S.append(s.stalls); M.append(s.message); A.append(s.assisted_m); G.append(s.gait.band if s.gait else "stock")
    Q = np.array(Q); step = np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1)
    W = np.concatenate([[0.0], np.cumsum(np.where(step < 0.3, step, 0.0))])  # walked, stand-up jumps excluded
    runs[bal] = dict(s=s, Q=Q, D=np.array(D), F=np.array(F), S=np.array(S), M=M, W=W, A=np.array(A), G=G, done=s.route.done, n=k)
    print(mode, "steps", k, "done", s.route.done, "falls", s.falls, "stalls", s.stalls, "walked %.0f m" % W[-1])
L = runs[False]["s"].route.length_m; dt = runs[False]["s"].dt
s = runs[False]["s"]  # one model and one renderer for both (identical models)
R = mujoco.Renderer(s.model, 400, 640); pts = route_points_3d(s, xy)
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 19)
mid = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
big = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 30)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
fig = plt.figure(figsize=(12.8, 1.4), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); half = tile.half_m
ax.imshow(LightSource(315, 45).shade(tile.z, plt.cm.gist_earth, vert_exag=2, blend_mode="soft"), extent=(-1.5, tile.size_m - 1.5, -half, half), origin="lower", aspect="auto")
ax.plot(xy[:, 0], xy[:, 1], color="#1f6feb" if route == "least_cost" else "#d64541", lw=2.5)
ax.set_xlim(-5, 375); ax.set_ylim(-40, 70); ax.axis("off"); fig.canvas.draw()
base = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB"); plt.close(fig)
BW, BH = base.size; to_px = lambda x, y: ((x + 5) / 380 * BW, BH - (y + 40) / 110 * BH)
def slope_deg(x, y, d=1.0):
    h = lambda a, b: float(tile.height_at(a + x0, b))
    return math.degrees(math.atan(math.hypot((h(x + d, y) - h(x - d, y)) / (2 * d), (h(x, y + d) - h(x, y - d)) / (2 * d))))
def mmss(t): return f"{int(t // 60):02d}:{int(t % 60):02d}"
cams = {}
for bal in (False, True):
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.distance = 3.6; c.elevation = -22
    cams[bal] = dict(cam=c, look=runs[bal]["Q"][0][:3].copy(), yaw=0.0)
name = "least-cost" if route == "least_cost" else "shortest"
N = max(r["n"] for r in runs.values()); frames = []
# title card
card = Image.new("RGB", (1280, 760), (25, 25, 30)); dc = ImageDraw.Draw(card)
dc.text((40, 250), f"Job A, {name} route ({L:.0f} m): {LABEL[MODES[0]].lower()} vs {LABEL[MODES[1]].lower()}", fill=(255, 210, 60), font=big)
dc.text((40, 305), f"Same start, same ground, same clock  ·  played at {SPEED}x  ·  leaper_phys 15 kg, stock CPG trot + route steering", fill=(230, 230, 230), font=font)
dc.text((40, 335), "Fall or 20 s stall: the robot is stood up 1 m further along the route (counted)  ·  SIMULATION ONLY", fill=(230, 230, 230), font=font)
frames += [np.asarray(card)] * 50
for j in list(range(0, N, STRIDE)) + [N - 1] * (3 * FPS):
    canvas = Image.new("RGB", (1280, 760), (238, 238, 238)); dc = ImageDraw.Draw(canvas)
    t = j * dt
    dc.rectangle((0, 0, 1280, 44), fill=(25, 25, 30))
    dc.text((14, 9), f"Job A · {name} route · {L:.0f} m", fill=(255, 210, 60), font=mid)
    dc.text((560, 9), f"clock {mmss(t)}  ·  {SPEED}x", fill=(255, 255, 255), font=mid)
    dc.text((1010, 12), "SIMULATION ONLY", fill=(200, 200, 200), font=font)
    mm = base.copy(); dm = ImageDraw.Draw(mm)
    for p, bal in enumerate((False, True)):
        r = runs[bal]; i = min(j, r["n"] - 1); arrived = r["done"] and j >= r["n"] - 1
        q = r["Q"][i]; s.data.qpos[:] = q; mujoco.mj_forward(s.model, s.data)
        cs = cams[bal]
        if np.linalg.norm(q[:2] - cs["look"][:2]) > 2.0: cs["look"] = q[:3].copy()
        cs["look"] += 0.4 * (q[:3] - cs["look"])
        if abs(nose_up(q[3:7])) < 0.5:
            y_ = torso_yaw(s.data); cs["yaw"] += 0.3 * math.atan2(math.sin(y_ - cs["yaw"]), math.cos(y_ - cs["yaw"]))
        cs["cam"].lookat[:] = cs["look"]; cs["cam"].azimuth = math.degrees(cs["yaw"]) + 180
        R.update_scene(s.data, cs["cam"]); draw_route(R.scene, pts)
        img = Image.fromarray(R.render()); di = ImageDraw.Draw(img)
        col = (90, 200, 90) if bal else (230, 230, 230)
        di.rectangle((0, 0, 640, 36), fill=(20, 20, 20))
        di.text((12, 6), LABEL[MODES[int(bal)]], fill=col, font=mid)
        recent = r["M"][max(0, i - STRIDE * 2):i + 1]
        flag = "ARRIVED" if arrived else next((m.split(" -")[0] for m in reversed(recent) if m.startswith(("FELL", "STALL"))), "")
        if flag: di.text((420, 3), flag, fill=(60, 200, 60) if flag == "ARRIVED" else (255, 60, 60), font=big)
        canvas.paste(img, (p * 640, 44))
        # stats panel
        x = p * 640 + 16; y = 452
        d_route, walked = r["D"][i], r["W"][i]; ti = i * dt
        dc.rectangle((p * 640 + 6, 448, p * 640 + 634, 616), outline=(180, 180, 180))
        dc.text((x, y), f"Route covered  {d_route:5.0f} m of {L:.0f} m  ({d_route / L:4.0%})", fill=(20, 20, 20), font=mid)
        dc.rectangle((x, y + 32, x + 600, y + 46), fill=(210, 210, 210)); dc.rectangle((x, y + 32, x + 600 * d_route / L, y + 46), fill=(40, 160, 60) if bal else (120, 120, 120))
        tl = f"ARRIVED in {mmss(ti)}" if arrived else mmss(ti)
        dc.text((x, y + 56), f"Time  {tl}", fill=(20, 20, 20), font=mid)
        dc.text((x + 320, y + 56), f"Avg speed  {d_route / max(ti, 1e-6):.2f} m/s", fill=(20, 20, 20), font=mid)
        dc.text((x, y + 88), f"Walked unaided  {d_route - r['A'][i]:.0f} m ({(d_route - r['A'][i]) / max(d_route, 1e-6):.0%})", fill=(20, 20, 20), font=font)
        dc.text((x + 320, y + 88), f"Falls  {r['F'][i]}     Stalls  {r['S'][i]}", fill=(180, 30, 30), font=mid)
        dc.text((x, y + 116), f"Slope {slope_deg(q[0], q[1]):.0f}°  ·  gait {r['G'][i]}", fill=(60, 60, 60), font=font)
        pitch = math.degrees(math.asin(max(-1, min(1, nose_up(q[3:7])))))
        dc.text((x + 320, y + 116), f"Nose  {pitch:+.0f}°", fill=(60, 60, 60), font=font)
        px, py = to_px(q[0], q[1]); c2 = (60, 220, 60) if bal else (255, 255, 255)
        dm.ellipse((px - 7, py - 7, px + 7, py + 7), fill=c2, outline=(0, 0, 0), width=2)
    canvas.paste(mm, (0, 760 - BH))
    dc.text((10, 760 - BH + 4), f"white = {LABEL[MODES[0]].lower()}   green = {LABEL[MODES[1]].lower()}", fill=(255, 255, 255), font=font)
    frames.append(np.asarray(canvas))
imageio.mimwrite(out, frames, fps=FPS, macro_block_size=2)
summary = {MODES[int(b)]: dict(arrived=bool(r["done"]), time_min=round(r["n"] * dt / 60, 2), route_m=round(float(r["D"][-1]), 1),
           walked_m=round(float(r["W"][-1]), 1), assisted_m=round(float(r["A"][-1]), 1), falls=int(r["F"][-1]), stalls=int(r["S"][-1]), avg_speed_mps=round(float(r["D"][-1]) / (r["n"] * dt), 3)) for b, r in runs.items()}
json.dump(dict(route=route, length_m=round(L, 1), speedup=SPEED, **summary), open(out.replace(".mp4", ".json"), "w"), indent=1)
print(json.dumps(summary))
