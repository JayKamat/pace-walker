import sys, time, json, numpy as np, mujoco, imageio
from PIL import Image, ImageDraw, ImageFont
from pace.play import PlaySession, quincy_job, draw_route
route = sys.argv[1]; out = sys.argv[2]; speedup = 16; max_steps = 200000
tile, xy, info = quincy_job("A", route)
s = PlaySession("medium", robot="leaper_phys", terrain=tile, route=xy)
# dense route line hugging the ground
d = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.5)), endpoint=False) for a, b in zip(xy[:-1], xy[1:])] + [xy[-1:]])
pts = np.column_stack([d, [s.u.ground_z(*p) + 0.03 for p in d]])
R = mujoco.Renderer(s.model, 540, 720)
R.scene.maxgeom  # noqa
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance = 3.5; cam.elevation = -30; cam_yaw = 0.0
import math
from pace.play import torso_yaw
# minimap: corridor heights, both routes
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
_, xy_o, info_o = quincy_job("A", "shortest" if route == "least_cost" else "least_cost")
half = tile.half_m; ext = (-1.5, tile.size_m - 1.5, -half, half)
fig = plt.figure(figsize=(3.8, 1.5), dpi=200); ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(LightSource(315, 45).shade(tile.z, plt.cm.gist_earth, vert_exag=2, blend_mode="soft"), extent=ext, origin="lower", aspect="auto")
ax.plot(xy_o[:, 0], xy_o[:, 1], color="#bbbbbb", lw=1.5, ls="--")
ax.plot(xy[:, 0], xy[:, 1], color="#1f6feb" if route == "least_cost" else "#d64541", lw=2.5)
ax.set_xlim(-5, 375); ax.set_ylim(-60, 90); ax.axis("off")
fig.canvas.draw(); base = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
W_, H_ = base.size
def to_px(x, y):  # axes coords -> pixels
    return (x + 5) / 380 * W_, H_ - (y + 60) / 150 * H_
plt.close(fig)
try: font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
except Exception: font = ImageFont.load_default()
frames = []; trail = []; t0 = time.time(); k = 0
label = "least-cost route" if route == "least_cost" else "shortest route"
while k < max_steps and not s.route.done:
    s.step(); k += 1
    if k % speedup: continue
    y_ = torso_yaw(s.data); cam_yaw += math.atan2(math.sin(y_ - cam_yaw), math.cos(y_ - cam_yaw)) * 0.1
    cam.azimuth = math.degrees(cam_yaw) + 180; cam.lookat[:] = s.data.qpos[:3]
    R.update_scene(s.data, cam); draw_route(R.scene, pts, rgba=(0.12, 0.44, 0.92, 1) if route == "least_cost" else (0.84, 0.27, 0.25, 1))
    img = Image.fromarray(R.render())
    m = base.copy(); dm = ImageDraw.Draw(m)
    trail.append(to_px(*s.data.qpos[:2]))
    if len(trail) > 1: dm.line(trail, fill=(255, 255, 255), width=2)
    x, y = trail[-1]; dm.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 255, 0), outline=(0, 0, 0))
    m = m.resize((360, int(360 * H_ / W_)))
    canvas = Image.new("RGB", (720 + 360, 540), (245, 245, 245)); canvas.paste(img, (0, 0)); canvas.paste(m, (720, 60))
    dc = ImageDraw.Draw(canvas)
    txt = [f"Quincy job A: {label}", f"planned {s.route.length_m:.0f} m, P(fall) {info['p_fall']:.2f} (illustrative)",
           f"progress {s.route.progress:.0%}", f"falls {s.falls}   stalls {s.stalls}   time {k*s.dt/60:.1f} min",
           f"leaper_phys 15 kg, medium trot, x{speedup} speed", "SIMULATION ONLY"]
    for i, t in enumerate(txt): dc.text((735, 380 + i * 25), t, fill=(20, 20, 20), font=font)
    frames.append(np.asarray(canvas))
res = dict(route=route, planned_m=round(s.route.length_m, 1), walked_m=round(s.walked_m, 1), falls=s.falls, stalls=s.stalls,
           reached=s.route.done, progress=round(s.route.progress, 3), sim_min=round(k*s.dt/60, 2), p_fall_illustrative=round(info["p_fall"], 3))
print(json.dumps(res), "compute s", round(time.time() - t0))
imageio.mimwrite(out, frames, fps=20, macro_block_size=8)
json.dump(res, open(out.replace(".mp4", ".json"), "w"))
