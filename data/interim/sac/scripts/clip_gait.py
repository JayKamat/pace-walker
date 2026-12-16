"""One clip: a base gait (+ trained correction if a checkpoint is given) on a course.
uv run python clip_gait.py <gait> <checkpoint|none> <load> <flat|quincy> <out.npz> [steps]"""
import os, sys
os.environ["MUJOCO_GL"] = "glfw"
import numpy as np
from gaits import GaitEnv
from pace.gait.cpg_check import _render_following_torso

gait, ckpt, load, course, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
steps = int(sys.argv[6]) if len(sys.argv) > 6 else 400
kw = dict(render_mode="rgb_array", width=640, height=360,
          default_camera_config={"distance": 3.0, "elevation": -15.0, "azimuth": 110.0})
if course == "quincy":
    from pace.play import quincy_patch
    kw["terrain"] = quincy_patch()
env = GaitEnv("leaper_phys", [load], gait, **kw)
env.reset(seed=0, options={"load": load})
policy = None
if ckpt != "none":
    from pace.train.sac import SacWalker
    policy = SacWalker(env.env, ckpt)
u = env.env.unwrapped
frames, xs, work = [], [], np.zeros(12)
fell = False
for _ in range(steps):
    frames.append(_render_following_torso(env.env)); xs.append(float(u.data.qpos[0]))
    _, _, fell, trunc, _ = env.step(policy.act() if policy else np.zeros(12))
    work += np.abs(u.data.qfrc_actuator[6:18] * u.data.qvel[6:18]) * u.dt
    if fell or trunc: break
front = work[:6].sum() / work.sum()
np.savez_compressed(out, frames=np.array(frames), xs=np.array(xs), fell=fell, front=front)
print(out, len(frames), round(xs[-1], 2), "fell" if fell else "ok", "front work share", round(front, 2))
