"""Playground's PPO-trained Go1 policy (ONNX) in plain MuJoCo, with PACE payload and terrain.
uv run --with onnxruntime python go1_clip.py <flat|rough|quincy> <payload_frac> <vx m/s> <out.npz> [seconds]
Simulation only. The policy was trained by Google DeepMind (MuJoCo Playground) on flat and
rough ground with +-1 kg torso randomisation; payloads above that are outside its training."""
import os, sys, json
os.environ["MUJOCO_GL"] = "glfw"
from pathlib import Path
import numpy as np, mujoco, onnxruntime as rt

ROOT = Path(__file__).resolve().parents[4]
PG = ROOT / "data/external/mujoco_playground/rss2025/mujoco_playground"
GO1 = PG / "_src/locomotion/go1/xmls"
MEN = ROOT / "data/external/mujoco_menagerie/unitree_go1"
ONNX = PG / "experimental/sim2sim/onnx/go1_policy.onnx"
terrain, frac, vx, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
seconds = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
render = os.environ.get("GO1_RENDER", "1") == "1"

# Playground's XML finds the Go1 meshes at rss2025/mujoco_menagerie (a symlink to our clone)
scene = "scene_mjx_feetonly_flat_terrain.xml" if terrain == "flat" else "scene_mjx_feetonly_rough_terrain.xml"
spec = mujoco.MjSpec.from_file(str(GO1 / scene))
for a in [*spec.textures, *spec.hfields]:  # scene files live next to the scene, not the meshes
    if a.file.startswith("assets/"):
        a.file = str(GO1 / a.file)
base_mass = sum(b.mass for b in spec.bodies)  # robot only (world adds nothing)
tile = None
if terrain == "quincy":
    sys.path.insert(0, str(ROOT / "src"))
    from pace.play import quincy_patch
    from pace.sim.model import load_heights, spawn_ground_z, start_xy
    tile = quincy_patch()
    h = spec.hfields[0]; h.file = ""; n = tile.z.shape[0]; h.nrow = h.ncol = n
    span = max(float(tile.z.max() - tile.z.min()), 1e-3)
    h.size = [tile.half_m, tile.half_m, span, 0.2]
    h.userdata = ((tile.z - tile.z.min()) / span).ravel().tolist()
    x0, z0 = start_xy(tile)[0], spawn_ground_z(tile)
    floor = spec.geom("floor"); floor.pos = [-x0, 0, float(tile.z.min()) - z0]
if frac > 0:
    # its own body fixed to the trunk: the trunk's inertia is given explicitly, so a geom added
    # to the trunk itself would not change its mass
    box = spec.body("trunk").add_body(name="payload", pos=[0, 0, 0.09])
    box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.07, 0.04], mass=frac * base_mass,
                 contype=0, conaffinity=0, rgba=[0.9, 0.45, 0.1, 1])
m = spec.compile(); d = mujoco.MjData(m)
assert abs(m.body_mass.sum() - (1 + frac) * base_mass) < 1e-3, m.body_mass.sum()
if tile is not None:
    load_heights(m, tile)
mujoco.mj_resetDataKeyframe(m, d, 0)
if seed:  # small start-pose noise so seeds differ
    d.qpos[7:] += np.random.default_rng(seed).uniform(-0.05, 0.05, 12)
if tile is not None:  # stand on the ground under the start point, not above the highest spot
    d.qpos[2] += float(tile.height_at(x0, 0.0)) - z0 + 0.02
m.opt.timestep = 0.004; n_sub = 5  # 50 Hz policy, as in Playground's sim2sim script
home = np.array(m.keyframe("home").qpos[7:]); last = np.zeros(12, np.float32)
pol = rt.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
cmd = np.array([vx, 0.0, 0.0], np.float32)

def obs():
    g = d.site_xmat[m.site("imu").id].reshape(3, 3).T @ np.array([0, 0, -1])
    return np.hstack([d.sensor("local_linvel").data, d.sensor("gyro").data, g, d.qpos[7:] - home,
                      d.qvel[6:], last, cmd]).astype(np.float32)

m.vis.headlight.ambient[:] = 0.45; m.vis.headlight.diffuse[:] = 0.6  # brighter view
R = mujoco.Renderer(m, 360, 640); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.elevation, cam.azimuth = 1.6, -15, 120
trunk = m.body("trunk").id
frames, xs, work = [], [], np.zeros(12); fell = False; x_start = float(d.qpos[0])
for k in range(int(seconds * 50)):
    last = pol.run(["continuous_actions"], {"obs": obs().reshape(1, -1)})[0][0].astype(np.float32)
    d.ctrl[:] = last * 0.5 + home
    for _ in range(n_sub):
        mujoco.mj_step(m, d)
    work += np.abs(d.qfrc_actuator[6:18] * d.qvel[6:18]) * 0.02
    if k % 2 == 0 and render:
        cam.lookat[:] = d.xpos[trunk]; R.update_scene(d, cam); frames.append(R.render().copy())
    if k % 2 == 0:
        xs.append(float(d.qpos[0]) - x_start)
    if d.xmat[trunk].reshape(3, 3)[2, 2] < 0.3:  # trunk tipped past ~70 degrees
        fell = True; break
front = float(work[:6].sum() / work.sum())  # FR, FL hips/thighs/calves come first in Go1
info = dict(robot_kg=base_mass, payload_kg=frac * base_mass, walked_m=xs[-1], seconds=len(xs) / 25, fell=fell, front=front)
if render:
    np.savez_compressed(out, frames=np.array(frames), xs=np.array(xs), info=json.dumps(info))
print(terrain, frac, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in info.items()}))
