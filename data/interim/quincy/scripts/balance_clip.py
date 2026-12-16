"""Before/after clip of the balance reflex at a fall site on a job A route, real speed, side by side.
usage: balance_clip.py <route> <fall_number> <out.mp4>   (simulation only)"""
import sys, math, numpy as np, mujoco, imageio
from PIL import Image, ImageDraw, ImageFont
from pace.play import PlaySession, quincy_job, draw_route, route_points_3d, torso_yaw, nose_up
route, nfall, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
PRE, POST = 100, 180
tile, xy, info = quincy_job("A", route)
runs = {}
for bal in (False, True):
    s = PlaySession("medium", robot="leaper_phys", terrain=tile, route=xy, balance=bal)
    Q, D, F, M = [], [], [], []; k = 0; fall_step = None
    while k < 120000 and not s.route.done:
        fell = s.step(); k += 1
        Q.append(s.data.qpos.copy()); D.append(float(s.route.s[s.route.i])); F.append(s.falls); M.append(s.message)
        if not bal and fell and s.falls == nfall: fall_step = k - 1
        if not bal and fall_step is not None and k > fall_step + POST: break
        if bal and D[-1] > runs[False]["d1"] + 6: break
    if not bal:
        a = max(0, fall_step - PRE); runs[bal] = dict(s=s, Q=Q, D=D, F=F, M=M, a=a, d0=D[a], d1=D[fall_step], fall=fall_step)
    else:
        a = int(np.searchsorted(D, runs[False]["d0"])); runs[bal] = dict(s=s, Q=Q, D=D, F=F, M=M, a=a)
    print("balance", bal, "steps", k, "falls so far", s.falls, "clip starts at step", a, "route m", round(D[a], 1))
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
big = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 30)
frames = []
card = Image.new("RGB", (1280, 600), (25, 25, 30)); dc = ImageDraw.Draw(card)
name = "least-cost" if route == "least_cost" else "shortest"
dc.text((40, 200), f"BALANCE REFLEX off vs on  -  {name} route, {runs[False]['d1']:.0f} m along", fill=(255, 210, 60), font=big)
dc.text((40, 250), "Left: stock trot. Right: same trot + reflex (front legs shorten as the nose rises).", fill=(230, 230, 230), font=font)
dc.text((40, 282), "Same ground, same seed, real speed, side view  ·  leaper_phys 15 kg  ·  SIMULATION ONLY", fill=(230, 230, 230), font=font)
frames += [np.asarray(card)] * 50
rend = {}
for bal in (False, True):
    r = runs[bal]; s = r["s"]
    s = runs[False]["s"]  # one renderer and one model for both runs (the models are identical)
    if bal is False:
        R = mujoco.Renderer(s.model, 560, 640); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance = 3.0; cam.elevation = -12
        pts = route_points_3d(s, xy)
    imgs = []
    look = r["Q"][r["a"]][:3].copy(); s.data.qpos[:] = r["Q"][r["a"]]; mujoco.mj_forward(s.model, s.data); yaw = torso_yaw(s.data)
    for j in range(r["a"], min(len(r["Q"]), r["a"] + PRE + POST)):
        q = r["Q"][j]; s.data.qpos[:] = q; mujoco.mj_forward(s.model, s.data)
        if np.linalg.norm(q[:2] - look[:2]) > 2.0: look = q[:3].copy()
        look += 0.08 * (q[:3] - look); y_ = torso_yaw(s.data)
        if abs(nose_up(q[3:7])) < 0.5: yaw += 0.03 * math.atan2(math.sin(y_ - yaw), math.cos(y_ - yaw))
        cam.lookat[:] = look; cam.azimuth = math.degrees(yaw) + 90
        R.update_scene(s.data, cam); draw_route(R.scene, pts)
        img = Image.fromarray(R.render()); di = ImageDraw.Draw(img)
        di.rectangle((0, 0, 640, 40), fill=(20, 20, 20)); di.rectangle((0, 524, 640, 560), fill=(20, 20, 20))
        di.text((12, 8), "BALANCE ON" if bal else "BALANCE OFF (stock trot)", fill=(120, 220, 120) if bal else (240, 240, 240), font=font)
        pitch = math.degrees(math.asin(max(-1, min(1, nose_up(q[3:7])))))
        di.text((12, 530), f"{r['D'][j]:.0f} m · nose {pitch:+.0f}° · falls {r['F'][j]}", fill=(240, 240, 240), font=font)
        if r["M"][j].startswith("FELL"): di.text((330, 6), "FELL", fill=(255, 60, 60), font=big)
        imgs.append(np.asarray(img))
    rend[bal] = imgs
n = max(len(rend[False]), len(rend[True]))
for i in range(n):
    L = rend[False][min(i, len(rend[False]) - 1)]; Rr = rend[True][min(i, len(rend[True]) - 1)]
    f = np.concatenate([L, Rr], axis=1); f = np.pad(f, ((0, 40), (0, 0), (0, 0)), constant_values=245)
    frames.append(f)
imageio.mimwrite(out, frames, fps=20, macro_block_size=2)
