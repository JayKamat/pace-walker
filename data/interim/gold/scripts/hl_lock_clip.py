"""Stream a video of the locked setting: heavy-lift Go1, side packs, job A least-cost, sensor
noise from ``seed``. Frames go straight to the file (never held in memory).
uv run python hl_lock_clip.py <policy.pt> <kg> <seed> <out.mp4> [every]"""
import math
import os
import sys

os.environ["MUJOCO_GL"] = "glfw"
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pace.core.geometry import wrap_angle
from pace.play import STALL_S, RouteFollower, draw_route, quincy_job, torso_yaw
from pace.registry import ROBOTS, WALKERS
from pace.sim.go1 import FALL_UPRIGHT, route_command

pol, kg, seed, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
every = int(sys.argv[5]) if len(sys.argv) > 5 else 10
tile, xy, _ = quincy_job("A", "least_cost")
rk = {"motor_rated_nm": float(os.environ["RATED_NM"])} if os.environ.get("RATED_NM") else {}
if os.environ.get("HEIGHT_SCAN"):
    rk["height_scan"] = True
speed = float(os.environ.get("SPEED", "0.8"))
env, _ = ROBOTS.get("go1_hl")(kg / 85.5, terrain=tile, max_steps=10**9, payload_layout="panniers", noise=True, **rk)
walker = WALKERS.get("go1_ppo")(env, pol)
f = RouteFollower(xy)
env.reset(seed=seed)
m, d = env.model, env.data
m.vis.map.znear = 0.002
m.vis.headlight.ambient[:] = 0.85
m.vis.headlight.diffuse[:] = 0.7
m.vis.global_.offwidth, m.vis.global_.offheight = 960, 540
R = mujoco.Renderer(m, 540, 960)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.elevation = 4.2, -18
dense = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.5)), endpoint=False)
                        for a, b in zip(xy[:-1], xy[1:])] + [xy[-1:]])
pts = np.column_stack([dense, [env.ground_z(x, y) + 0.03 for x, y in dense]])
font = ImageFont.load_default(size=22)
W = imageio.get_writer(out, fps=25, codec="libx264", quality=7, macro_block_size=8)
falls = stalls = k = 0
stall_i, stall_t, cam_yaw = 0, 0.0, 0.0


def snap():
    global cam_yaw
    cam_yaw += 0.1 * wrap_angle(torso_yaw(d) - cam_yaw)
    cam.lookat[:] = d.xpos[env.trunk]; cam.azimuth = math.degrees(cam_yaw) + 180
    R.update_scene(d, cam)
    draw_route(R.scene, pts[np.linalg.norm(pts[:, :2] - d.qpos[:2], axis=1) < 15], width=0.05)
    im = Image.fromarray(R.render()); g = ImageDraw.Draw(im)
    knee = float(np.sqrt(env.heat)[[2, 5, 8, 11]].max())
    txt = (f"Heavy-lift Go1 (HYPOTHETICAL{', cooled knees' if rk else ''}) + {kg:.0f} kg side packs, {speed} m/s   SIMULATION ONLY\n"
           f"job A least-cost  {k * env.dt / 60:4.1f} min  {f.s[f.i]:5.0f} / {f.length_m:.0f} m   "
           f"falls {falls}  stalls {stalls}   hottest knee {knee:3.0f} / {env.motor_rated_nm:.0f} N·m")
    g.rectangle((0, 0, 960, 58), fill=(0, 0, 0)); g.multiline_text((10, 4), txt, fill=(255, 255, 255), font=font)
    W.append_data(np.asarray(im))


def stand_up():
    global stall_i, stall_t
    p = f.restart_point(); env.place(float(p[0]), float(p[1]), f.target_yaw(p)); stall_i, stall_t = f.i, 0.0


while k < 400_000:
    c = route_command(env, f, speed)
    if f.done:
        break
    if f.i != stall_i:
        stall_i, stall_t = f.i, 0.0
    stall_t += env.dt
    if stall_t >= STALL_S:
        stalls += 1; stand_up(); c = route_command(env, f, speed)
    env.set_command(c); env.step(walker.act()); k += 1
    if k % every == 0:
        snap()
    if env.upright() < FALL_UPRIGHT:
        falls += 1
        for _ in range(8):
            snap()
        stand_up()
for _ in range(25):
    snap()
W.close(); env.close()
print(f"{k * env.dt / 60:.1f} min, {falls} falls, {stalls} stalls")
