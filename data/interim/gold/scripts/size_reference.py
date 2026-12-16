"""Size reference: a 1.75 m person, the Go1 and the Go1-XL side by side (static pose, one scene).
uv run python size_reference.py <out.png>"""
import os
import sys

os.environ["MUJOCO_GL"] = "glfw"
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pace.sim.go1 import GO1_TASK, PAYLOAD_POS_M, PAYLOAD_SIZE_M, fetch_go1_assets, scale_spec

out = sys.argv[1]
pg, men = fetch_go1_assets()
world = mujoco.MjSpec()
world.meshdir = str(men / "assets")  # attached robots resolve meshes here
world.visual.headlight.ambient = [0.5, 0.5, 0.5]
world.visual.global_.offwidth, world.visual.global_.offheight = 1600, 900
world.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                  rgb1=[0.85, 0.85, 0.85], rgb2=[0.75, 0.75, 0.75], width=300, height=300)
world.add_material(name="grid", textures=["", "grid"], texrepeat=[10, 10])
world.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1], material="grid")
world.worldbody.add_light(pos=[0, -3, 4], dir=[0, 0.6, -0.8])

# person: simple capsule mannequin, 1.75 m
P = world.worldbody.add_body(name="person", pos=[-1.7, 0, 0])
skin, cloth = [0.85, 0.7, 0.6, 1], [0.25, 0.35, 0.55, 1]
for name, frm, r, c in (("leg_l", [0, 0.1, 0.05, 0, 0.1, 0.85], 0.07, cloth), ("leg_r", [0, -0.1, 0.05, 0, -0.1, 0.85], 0.07, cloth),
                        ("torso", [0, 0, 0.95, 0, 0, 1.4], 0.17, cloth), ("arm_l", [0, 0.26, 1.42, 0, 0.3, 0.85], 0.05, skin),
                        ("arm_r", [0, -0.26, 1.42, 0, -0.3, 0.85], 0.05, skin)):
    P.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=frm, size=[r, 0, 0], rgba=c)
P.add_geom(name="head", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, 1.64], size=[0.11, 0, 0], rgba=skin)

robots = (("go1_", 1.0, -0.2, 0.5), ("xl_", 1.6, 1.7, 0.958))  # prefix, scale, x, payload frac
for prefix, s, x, frac in robots:
    child = mujoco.MjSpec.from_file(str(pg / GO1_TASK / "go1_mjx_feetonly.xml"))
    child.meshdir = str(men / "assets")
    for mesh in child.meshes:  # absolute paths: attached meshes resolve against the parent
        mesh.file = str(men / "assets" / os.path.basename(mesh.file))
    scale_spec(child, s)
    kg = sum(b.mass for b in child.bodies)
    box = child.body("trunk").add_body(name="payload", pos=[v * s for v in PAYLOAD_POS_M])
    box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[v * s for v in PAYLOAD_SIZE_M], mass=frac * kg,
                 contype=0, conaffinity=0, rgba=[0.9, 0.45, 0.1, 1])
    frame = world.worldbody.add_frame(pos=[x, 0, 0])
    frame.attach_body(child.body("trunk"), prefix, "")
m = world.compile(); d = mujoco.MjData(m)
home = np.array([0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8])
for prefix, s, x, _ in robots:
    jid = m.joint(prefix + "FR_hip_joint").id  # free joint is just before the leg joints
    free = jid - 1
    qa = m.jnt_qposadr[free]
    d.qpos[qa: qa + 7] = [x, 0, 0.27 * s, 1, 0, 0, 0]
    d.qpos[qa + 7: qa + 19] = home
mujoco.mj_forward(m, d)
for prefix, s, x, _ in robots:  # rest the feet on the ground
    feet = [d.geom_xpos[m.geom(prefix + f).id][2] - m.geom_size[m.geom(prefix + f).id][0] for f in ("FR", "FL", "RR", "RL")]
    qa = m.jnt_qposadr[m.joint(prefix + "FR_hip_joint").id - 1]
    d.qpos[qa + 2] -= min(feet)
mujoco.mj_forward(m, d)
R = mujoco.Renderer(m, 900, 1600)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [0.05, 0, 0.75]; cam.distance, cam.azimuth, cam.elevation = 5.4, 90, -5
R.update_scene(d, cam); img = Image.fromarray(R.render()); dr = ImageDraw.Draw(img)
F = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"; f1, f2 = ImageFont.truetype(F, 34), ImageFont.truetype(F.replace(" Bold", ""), 24)
masses = {}
for prefix, s, x, frac in robots:
    masses[prefix] = sum(m.body_mass[i] for i in range(m.nbody) if m.body(i).name.startswith(prefix) and "payload" not in m.body(i).name)
dr.rectangle((0, 0, 1600, 200), fill=(250, 250, 250))
f3 = ImageFont.truetype(F, 26)
fy = 900 / 2 / np.tan(np.radians(m.vis.global_.fovy / 2))
px = lambda wx: 800 + (wx - cam.lookat[0]) * fy / cam.distance  # noqa: E731  (camera looks along +y)
labels = [(px(-1.7), ["Person", "1.75 m tall"]),
          (px(-0.2), ["Unitree Go1 (real)", f"{masses['go1_']:.1f} kg", "carries ~6 kg on rough ground"]),
          (px(1.7), ["Go1-XL (hypothetical, 1.6x)", f"{masses['xl_']:.1f} kg", "carries 50 kg (orange box)"])]
for cx, lines in labels:
    y = 25
    for k, t in enumerate(lines):
        font = f3 if k == 0 else f2
        w = dr.textlength(t, font=font)
        dr.text((cx - w / 2, y), t, fill=(20, 20, 20) if k == 0 else (70, 70, 70), font=font)
        y += 40 if k == 0 else 32
dr.text((20, 860), "Same scene, same camera, standing pose. Simulation models (MuJoCo Menagerie Go1; Go1-XL scaled by us).", fill=(60, 60, 60), font=f2)
img.save(out)
print(out, masses)
