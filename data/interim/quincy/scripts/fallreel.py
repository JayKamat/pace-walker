import sys, math, json, collections, numpy as np, mujoco, imageio
from PIL import Image, ImageDraw, ImageFont
from pace.play import PlaySession, quincy_job, draw_route, route_points_3d, torso_yaw
from pace.sim.model import start_xy
route = sys.argv[1]; out = sys.argv[2]
PRE, POST = 100, 30  # steps (5 s before the fall, 1.5 s after)
tile, xy, info = quincy_job("A", route)
s = PlaySession("medium", robot="leaper_phys", terrain=tile, route=xy)
x0 = start_xy(tile)[0]
def slope_deg(x, y, d=1.0):
    h = lambda a, b: float(tile.height_at(a + x0, b))
    gx = (h(x + d, y) - h(x - d, y)) / (2 * d); gy = (h(x, y + d) - h(x, y - d)) / (2 * d)
    return math.degrees(math.atan(math.hypot(gx, gy)))
hist = collections.deque(maxlen=PRE); clips = []; pending = None; k = 0
while k < 120000 and not s.route.done:
    fell = s.step(); k += 1
    st = (s.data.qpos.copy(), s.route.i, s.falls, s.stalls, k)
    if pending is not None:
        pending["frames"].append(st)
        if len(pending["frames"]) >= PRE + POST: clips.append(pending); pending = None
    hist.append(st)
    if fell and pending is None:
        x, y = s.data.qpos[:2]
        pending = dict(frames=list(hist), n=s.falls, at_m=float(s.route.s[s.route.i]), x=float(x), y=float(y),
                       slope=slope_deg(x, y), t_min=k * s.dt / 60)
if pending: clips.append(pending)
print(route, "falls", s.falls, "clips", len(clips))
pts = route_points_3d(s, xy)
R1 = mujoco.Renderer(s.model, 405, 540); R2 = mujoco.Renderer(s.model, 405, 540)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance = 3.0; cam.elevation = -25
side = mujoco.MjvCamera(); side.type = mujoco.mjtCamera.mjCAMERA_FREE; side.distance = 2.5; side.elevation = -10
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
    big = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 34)
except Exception: font = big = ImageFont.load_default()
# minimap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
fig = plt.figure(figsize=(5.4, 1.35), dpi=100); ax = fig.add_axes([0, 0, 1, 1])
half = tile.half_m
ax.imshow(LightSource(315, 45).shade(tile.z, plt.cm.gist_earth, vert_exag=2, blend_mode="soft"), extent=(-1.5, tile.size_m - 1.5, -half, half), origin="lower", aspect="auto")
ax.plot(xy[:, 0], xy[:, 1], color="#1f6feb" if route == "least_cost" else "#d64541", lw=2)
ax.set_xlim(-5, 375); ax.set_ylim(-60, 90); ax.axis("off"); fig.canvas.draw()
base = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB"); plt.close(fig)
W_, H_ = base.size
to_px = lambda x, y: ((x + 5) / 380 * W_, H_ - (y + 60) / 150 * H_)
name = "least-cost" if route == "least_cost" else "shortest"
frames = []
for c in clips:
    m = base.copy(); dm = ImageDraw.Draw(m)
    for o in clips:
        px, py = to_px(o["x"], o["y"]); dm.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(120, 120, 120))
    px, py = to_px(c["x"], c["y"]); dm.ellipse((px - 7, py - 7, px + 7, py + 7), fill=(255, 220, 0), outline=(0, 0, 0), width=2)
    title = [f"FALL {c['n']} of {s.falls}  -  {name} route", f"{c['at_m']:.0f} m along the {s.route.length_m:.0f} m route  ·  ground slope {c['slope']:.0f}° (1 m lidar)",
             f"sim time {c['t_min']:.1f} min  ·  leaper_phys 15 kg, medium trot  ·  real speed  ·  SIMULATION ONLY"]
    card = Image.new("RGB", (1080, 690), (25, 25, 30)); dc = ImageDraw.Draw(card)
    dc.text((40, 200), title[0], fill=(255, 210, 60), font=big)
    for i, t in enumerate(title[1:]): dc.text((40, 260 + 34 * i), t, fill=(230, 230, 230), font=font)
    card.paste(m, (0, 690 - H_))
    frames += [np.asarray(card)] * 30  # 1.5 s title card
    yaw0 = None
    for j, (q, i, nf, ns, kk) in enumerate(c["frames"]):
        s.data.qpos[:] = q; mujoco.mj_forward(s.model, s.data)
        if yaw0 is None: yaw0 = torso_yaw(s.data)
        look = s.data.qpos[:3].copy() if j < PRE else c["frames"][PRE - 1][0][:3]
        cam.lookat[:] = look; cam.azimuth = math.degrees(yaw0) + 180
        side.lookat[:] = look; side.azimuth = math.degrees(yaw0) + 90
        imgs = []
        for R, cm in ((R1, cam), (R2, side)):
            R.update_scene(s.data, cm); draw_route(R.scene, pts, rgba=(0.12, 0.44, 0.92, 1) if route == "least_cost" else (0.84, 0.27, 0.25, 1))
            imgs.append(R.render())
        canvas = Image.new("RGB", (1080, 690), (245, 245, 245))
        canvas.paste(Image.fromarray(imgs[0]), (0, 0)); canvas.paste(Image.fromarray(imgs[1]), (540, 0)); canvas.paste(m, (0, 690 - H_))
        dc = ImageDraw.Draw(canvas)
        dc.text((10, 8), "behind", fill=(255, 255, 255), font=font); dc.text((550, 8), "side", fill=(255, 255, 255), font=font)
        tag = f"FALL {c['n']}/{s.falls}  ·  {c['at_m']:.0f} m  ·  slope {c['slope']:.0f}°  ·  " + ("t-%.1f s" % ((PRE - 1 - j) * s.dt) if j < PRE else "FALLEN")
        dc.text((550, 412), tag, fill=(200, 30, 30) if j >= PRE - 1 else (20, 20, 20), font=font)
        frames.append(np.asarray(canvas))
imageio.mimwrite(out, frames, fps=20, macro_block_size=2)
json.dump([{k: v for k, v in c.items() if k != "frames"} for c in clips], open(out.replace(".mp4", ".json"), "w"), indent=1)
