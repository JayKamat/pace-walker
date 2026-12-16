"""Real-speed comparison: stock Leaper on flat, leaper_phys on flat, leaper_phys on Quincy."""
import sys, math, numpy as np, mujoco, imageio
from PIL import Image, ImageDraw, ImageFont
from pace.play import PlaySession, quincy_patch, torso_yaw
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
big = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 36)
cases = [("1/3  stock Leaper, flat floor", "0.22 kg, 150 N·m motors (ARC-RL as shipped)", dict(robot="leaper")),
         ("2/3  leaper_phys, flat floor", "15 kg, 80 N·m motors (scaled for payload work)", dict(robot="leaper_phys", terrain=quincy_patch(300, 200, 30.0)[0:0] if False else None)),
         ("3/3  leaper_phys, Quincy lidar patch", "same robot on real ground (patch 300,200, ~9° mean slope)", dict(robot="leaper_phys", terrain=quincy_patch()))]
which = int(sys.argv[2]); frames = []
for title, sub, kw in cases[which:which + 1]:
    s = PlaySession("medium", **kw)
    if kw.get("terrain") is None: s.model.vis.map.znear = 0.01
    R = mujoco.Renderer(s.model, 540, 960)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance = 2.6; cam.elevation = -15
    card = Image.new("RGB", (960, 540), (25, 25, 30)); dc = ImageDraw.Draw(card)
    dc.text((40, 200), title, fill=(255, 210, 60), font=big); dc.text((40, 260), sub, fill=(230, 230, 230), font=font)
    dc.text((40, 292), "stock CPG trot, medium preset, straight ahead · real speed · SIMULATION ONLY", fill=(230, 230, 230), font=font)
    frames += [np.asarray(card)] * 40
    look = s.data.qpos[:3].copy(); yaw = torso_yaw(s.data)
    for k in range(400):
        s.step()
        look += 0.08 * (s.data.qpos[:3] - look)
        y_ = torso_yaw(s.data); yaw += 0.03 * math.atan2(math.sin(y_ - yaw), math.cos(y_ - yaw))
        cam.lookat[:] = look; cam.azimuth = math.degrees(yaw) + 120
        R.update_scene(s.data, cam); img = Image.fromarray(R.render()); di = ImageDraw.Draw(img)
        di.rectangle((0, 500, 960, 540), fill=(20, 20, 20))
        di.text((12, 508), f"{title.split('  ')[1]} · speed {s.speed:.2f} m/s · {k*s.dt:.1f} s · falls {s.falls}", fill=(240, 240, 240), font=font)
        frames.append(np.asarray(img))
    print(title, "x", round(float(s.data.qpos[0]), 2), "falls", s.falls)
    s.close()
np.save(sys.argv[1], np.stack(frames))
