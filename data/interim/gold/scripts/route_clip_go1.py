"""Record the Go1 following one job A route (chase camera, route drawn on the ground, HUD).
uv run python route_clip_go1.py <least_cost|shortest> <load> <policy .pt|pretrained> <out.npz> [every]
Saves frames (one every ``every`` control steps = 0.02 s each) and the robot's path."""

import math
import os
import sys

os.environ["MUJOCO_GL"] = "glfw"
import mujoco
import numpy as np

from pace.play import STALL_S, RouteFollower, draw_route, quincy_job, torso_yaw
from pace.sim.go1 import FALL_UPRIGHT as GO1_FALL_UPRIGHT
from pace.sim.go1 import route_command
from pace.core.geometry import wrap_angle
from pace.registry import ROBOTS, WALKERS

route, load, policy, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
every = int(sys.argv[5]) if len(sys.argv) > 5 else 10
tile, xy, info = quincy_job("A", route)
env, _ = ROBOTS.get(os.environ.get("ROBOT", "go1"))(load, terrain=tile, max_steps=10**9, payload_layout=os.environ.get("LAYOUT", "top"))
walker = WALKERS.get("go1_ppo")(env, policy)
f = RouteFollower(xy)
env.reset(seed=0)
m, d = env.model, env.data
m.vis.map.znear = 0.002
m.vis.headlight.ambient[:] = 0.85
m.vis.headlight.diffuse[:] = 0.7  # the rock texture is dark
R = mujoco.Renderer(m, 360, 640)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.elevation = 2.2, -18
step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
dense = np.concatenate(
    [
        np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.5)), endpoint=False)
        for a, b in zip(xy[:-1], xy[1:])
    ]
    + [xy[-1:]]
)
pts = np.column_stack([dense, [env.ground_z(x, y) + 0.03 for x, y in dense]])
frames, path, hud = [], [], []
falls = stalls = k = 0
stall_i, stall_t, cam_yaw = 0, 0.0, 0.0
assisted = 0.0


def stand_up():
    global assisted, stall_i, stall_t
    before = float(f.s[f.i])
    p = f.restart_point()
    assisted += float(f.s[f.i]) - before
    env.place(float(p[0]), float(p[1]), f.target_yaw(p))
    stall_i, stall_t = f.i, 0.0


def snap():
    global cam_yaw
    cam_yaw += 0.1 * wrap_angle(torso_yaw(d) - cam_yaw)
    cam.lookat[:] = d.xpos[env.trunk]
    cam.azimuth = math.degrees(cam_yaw) + 180
    R.update_scene(d, cam)
    near = pts[np.linalg.norm(pts[:, :2] - d.qpos[:2], axis=1) < 12]
    draw_route(R.scene, near, width=0.03)
    frames.append(R.render().copy())
    path.append(d.qpos[:2].copy())
    hud.append((k * env.dt, float(f.s[f.i]), f.length_m, falls, stalls))


while k < 400_000:
    command = route_command(env, f)
    if f.done:
        break
    if f.i != stall_i:
        stall_i, stall_t = f.i, 0.0
    stall_t += env.dt
    if stall_t >= STALL_S:
        stalls += 1
        stand_up()
        command = route_command(env, f)
    env.set_command(command)
    env.step(walker.act())
    k += 1
    if k % every == 0:
        snap()
    if env.upright() < GO1_FALL_UPRIGHT:
        falls += 1
        for _ in range(8):
            snap()
        stand_up()
snap()
np.savez_compressed(
    out,
    frames=np.array(frames),
    path=np.array(path),
    hud=np.array(hud),
    route=xy,
    falls=falls,
    stalls=stalls,
    reached=f.done,
    seconds=k * env.dt,
)
print(
    route,
    load,
    "reached" if f.done else "not reached",
    f"{k * env.dt / 60:.1f} min",
    falls,
    "falls",
    stalls,
    "stalls",
    len(frames),
    "frames",
)
