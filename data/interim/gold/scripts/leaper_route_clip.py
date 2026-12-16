"""Record the Leaper (terrain-aware trot) following one job A route, matching route_clip_go1.py.
uv run python leaper_route_clip.py <least_cost|shortest> <load> <out.npz> [seconds per frame]"""
import math
import os
import sys

os.environ["MUJOCO_GL"] = "glfw"
import mujoco
import numpy as np

from pace.core.geometry import wrap_angle
from pace.play import PlaySession, draw_route, quincy_job, route_points_3d, torso_yaw

route, load, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
per_frame = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
tile, xy, info = quincy_job("A", route)
s = PlaySession("medium", load, 0, robot="leaper_phys", terrain=tile, route=xy, terrain_gait=True)
every = max(1, int(round(per_frame / s.dt)))
s.model.vis.headlight.ambient[:] = 0.6
R = mujoco.Renderer(s.model, 360, 640)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.elevation = 3.4, -18
pts = route_points_3d(s, xy)
frames, path, hud = [], [], []
cam_yaw, k, last_falls = 0.0, 0, 0


def snap():
    global cam_yaw
    cam_yaw += 0.1 * wrap_angle(torso_yaw(s.data) - cam_yaw)
    cam.lookat[:] = s.data.qpos[:3]; cam.azimuth = math.degrees(cam_yaw) + 180
    R.update_scene(s.data, cam)
    near = pts[np.linalg.norm(pts[:, :2] - s.data.qpos[:2], axis=1) < 15]
    draw_route(R.scene, near, width=0.04)
    frames.append(R.render().copy()); path.append(s.data.qpos[:2].copy())
    hud.append((k * s.dt, float(s.route.s[s.route.i]), s.route.length_m, s.falls, s.stalls))


while k < 200_000 and not s.route.done:
    s.step(); k += 1
    if k % every == 0:
        snap()
snap()
np.savez_compressed(out, frames=np.array(frames), path=np.array(path), hud=np.array(hud), route=xy,
                    falls=s.falls, stalls=s.stalls, reached=s.route.done, seconds=k * s.dt)
print("leaper", route, load, f"{k * s.dt / 60:.1f} min", s.falls, "falls", s.stalls, "stalls", len(frames), "frames")
