"""3x3 snapshot sheet (first frame) and combined 5 s video of the candidate robots."""
import json, sys
import imageio, numpy as np
from PIL import Image, ImageDraw, ImageFont

S = sys.argv[1]
ORDER = [("leaper_phys", "Leaper, scaled (current robot)"), ("leaper", "Leaper, stock"), ("bastion", "Bastion"),
         ("queen", "Queen (6 legs)"), ("tick", "Tick (6 legs)"), ("spot", "Boston Dynamics Spot"),
         ("go2", "Unitree Go2"), ("go1", "Unitree Go1"), ("anymal_c", "ANYmal C")]
f1 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
f2 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
data = []
for key, title in ORDER:
    d = np.load(f"{S}/lu_{key}.npz"); i = json.loads(str(d["info"]))
    nm = i["peak_nm"]; nm = f"{nm:.0f} N·m motors" if nm and nm < 500 else "motor limit not in file"
    line = f"{i['mass_kg']:.3g} kg · {i['motors']} motors · {nm} · body {i['height_m']:.2f} m high"
    tail = f"walked {i['walked_m']:.1f} m in 5 s · {i['moves']}" if "walked_m" in i else i["moves"]
    data.append((title, line, tail, d["frames"]))

def tile(k, j):
    title, line, tail, fr = data[k]
    im = Image.fromarray(fr[min(j, len(fr) - 1)]); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 480, 66], fill=(0, 0, 0))
    dr.text((6, 3), title, fill="white", font=f1); dr.text((6, 28), line, fill=(200, 200, 200), font=f2)
    dr.text((6, 47), tail, fill=(255, 220, 90), font=f2)
    return np.array(im)

def grid(j):
    g = np.vstack([np.hstack([tile(3 * r + c, j) for c in range(3)]) for r in range(3)])
    im = Image.fromarray(g); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 1052, 1440, 1080], fill=(0, 0, 0))
    dr.text((8, 1056), "Candidate robots in MuJoCo, flat ground, no load. Top five ship with a gait; bottom four are accurate open models with no gait yet. Simulation only.", fill="yellow", font=f2)
    return np.array(im)

imageio.imwrite("../robot_lineup_snapshot.png", grid(0))
imageio.mimsave("../robot_lineup_5s.mp4", [grid(j) for j in range(100)], fps=20)
