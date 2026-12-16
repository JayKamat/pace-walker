"""Real-speed reels at key points of a job A route (simulation only).
usage: keyreel.py <route> <out.mp4>"""
import sys, math, json, numpy as np, mujoco, imageio
from PIL import Image, ImageDraw, ImageFont
from pace.play import PlaySession, quincy_job, draw_route, route_points_3d, torso_yaw
from pace.sim.model import start_xy
route, out = sys.argv[1], sys.argv[2]
PRE_S, CLIP_S = 3.0, 12.0
tile, xy, info = quincy_job("A", route)
s = PlaySession("medium", robot="leaper_phys", terrain=tile, route=xy)
x0 = start_xy(tile)[0]
def slope_deg(x, y, d=1.0):
    h = lambda a, b: float(tile.height_at(a + x0, b))
    return math.degrees(math.atan(math.hypot((h(x+d, y)-h(x-d, y))/(2*d), (h(x, y+d)-h(x, y-d))/(2*d))))
# 1) run once, keep every control step
Q, I, F, S, MSG = [], [], [], [], []
k = 0
while k < 120000 and not s.route.done:
    s.step(); k += 1
    Q.append(s.data.qpos.copy()); I.append(s.route.i); F.append(s.falls); S.append(s.stalls); MSG.append(s.message)
I = np.array(I); dist = s.route.s[I]; dt = s.dt; L = s.route.length_m
print(route, "steps", k, "falls", s.falls, "stalls", s.stalls, "done", s.route.done)
# 2) key points: start, quarter marks, finish, and the 2 steepest spots on the route (>=30 m apart)
d = np.arange(0, L, 1.0)
pts_xy = np.array([np.interp(d, s.route.s, xy[:, 0]), np.interp(d, s.route.s, xy[:, 1])]).T
sl = np.array([slope_deg(*p) for p in pts_xy])
steep = []
for j in np.argsort(-sl):
    if 15 < d[j] < L - 15 and all(abs(d[j] - q) > 30 for q in steep): steep.append(float(d[j]))
    if len(steep) == 2: break
keys = [("start", 0.0), ("quarter", L/4), ("halfway", L/2), ("three quarters", 3*L/4)]
keys += [(f"steepest spot {n+1}", q) for n, q in enumerate(sorted(steep))]
keys = sorted(keys, key=lambda t: t[1]) + [("goal", L)]
def step_at(m):  # first step whose route progress reaches m
    j = int(np.searchsorted(dist, min(m, dist[-1])))
    return min(j, len(Q) - 1)
# 3) render
R = mujoco.Renderer(s.model, 540, 960)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance = 3.2; cam.elevation = -18
pts3 = route_points_3d(s, xy)
colour = (0.12, 0.44, 0.92, 1) if route == "least_cost" else (0.84, 0.27, 0.25, 1)
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
    big = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 36)
except Exception: font = big = ImageFont.load_default()
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
fig = plt.figure(figsize=(3.2, 1.26), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); half = tile.half_m
ax.imshow(LightSource(315, 45).shade(tile.z, plt.cm.gist_earth, vert_exag=2, blend_mode="soft"), extent=(-1.5, tile.size_m-1.5, -half, half), origin="lower", aspect="auto")
ax.plot(xy[:, 0], xy[:, 1], color=colour[:3], lw=2); ax.set_xlim(-5, 375); ax.set_ylim(-60, 90); ax.axis("off"); fig.canvas.draw()
base = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB"); plt.close(fig)
W_, H_ = base.size; to_px = lambda x, y: ((x+5)/380*W_, H_-(y+60)/150*H_)
name = "least-cost" if route == "least_cost" else "shortest"
frames, index = [], []
for n, (label, m) in enumerate(keys, 1):
    j0 = step_at(m); a = max(0, j0 - int(PRE_S/dt)); b = min(len(Q), a + int(CLIP_S/dt))
    if label == "goal": a = max(0, len(Q) - int(CLIP_S/dt)); b = len(Q)
    q0 = Q[j0 if label != "goal" else -1]; slope_here = slope_deg(q0[0], q0[1])
    mm = base.copy(); dm = ImageDraw.Draw(mm); px, py = to_px(q0[0], q0[1])
    dm.ellipse((px-6, py-6, px+6, py+6), fill=(255, 220, 0), outline=(0, 0, 0), width=2)
    card = Image.new("RGB", (960, 660), (25, 25, 30)); dc = ImageDraw.Draw(card)
    dc.text((40, 170), f"{n}/{len(keys)}  {label.upper()}  -  {name} route", fill=(255, 210, 60), font=big)
    dc.text((40, 230), f"{m:.0f} m of {L:.0f} m  ·  ground slope here {slope_here:.0f}° (1 m lidar)", fill=(230, 230, 230), font=font)
    dc.text((40, 262), "real speed  ·  leaper_phys 15 kg, stock CPG trot + route steering  ·  SIMULATION ONLY", fill=(230, 230, 230), font=font)
    card.paste(mm.resize((640, 252)), (160, 360))
    index.append(dict(clip=n, key_point=label, route_m=round(m, 1), slope_deg=round(slope_here, 1),
                      video_start_s=round(len(frames)/20, 1), sim_time_min=round(a*dt/60, 2),
                      falls_in_clip=int(F[b-1]-F[max(a-1,0)]), stalls_in_clip=int(S[b-1]-S[max(a-1,0)])))
    frames += [np.asarray(card)] * 40
    look = Q[a][:3].copy(); yaw = torso_yaw_q = math.atan2(2*(Q[a][3]*Q[a][6]+Q[a][4]*Q[a][5]), 1-2*(Q[a][5]**2+Q[a][6]**2))
    for j in range(a, b):
        q = Q[j]; s.data.qpos[:] = q; mujoco.mj_forward(s.model, s.data)
        tgt = q[:3]
        if np.linalg.norm(tgt[:2] - look[:2]) > 2.0: look = tgt.copy()  # after a stand-up jump: cut
        look += 0.08 * (tgt - look)
        y_ = torso_yaw(s.data); yaw += 0.03 * math.atan2(math.sin(y_-yaw), math.cos(y_-yaw))
        cam.lookat[:] = look; cam.azimuth = math.degrees(yaw) + 180
        R.update_scene(s.data, cam); draw_route(R.scene, pts3, rgba=colour)
        img = Image.fromarray(R.render()); di = ImageDraw.Draw(img)
        mm = base.copy(); dm = ImageDraw.Draw(mm); px, py = to_px(q[0], q[1])
        dm.ellipse((px-5, py-5, px+5, py+5), fill=(255, 220, 0), outline=(0, 0, 0)); img.paste(mm, (960-W_-8, 8))
        di.rectangle((0, 500, 960, 540), fill=(20, 20, 20))
        msg = MSG[j] if MSG[j].startswith(("FELL", "STALL", "GOAL")) else ""
        di.text((12, 508), f"{n}/{len(keys)} {label} · {name} · {dist[j]:.0f}/{L:.0f} m · slope {slope_deg(q[0], q[1]):.0f}° · falls {F[j]} · stalls {S[j]} · t {j*dt/60:.1f} min", fill=(240, 240, 240), font=font)
        if msg: di.text((12, 12), msg, fill=(255, 60, 60), font=big)
        frames.append(np.asarray(img.resize((960, 540))))
canvas = [np.pad(f, ((0, 660-f.shape[0]), (0, 0), (0, 0)), constant_values=245) if f.shape[0] < 660 else f for f in frames]
imageio.mimwrite(out, canvas, fps=20, macro_block_size=2)
json.dump(dict(route=route, planned_m=round(L, 1), falls=int(s.falls), stalls=int(s.stalls), reached=bool(s.route.done),
               sim_min=round(k*dt/60, 2), clips=index), open(out.replace(".mp4", ".json"), "w"), indent=1)
print(json.dumps(index))
