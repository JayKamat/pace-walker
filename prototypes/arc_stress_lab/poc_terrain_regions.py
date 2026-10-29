import sys, os, math, numpy as np
sys.path.insert(0, sys.argv[1])
import gymnasium as gym, src.envs
from src.controllers.cpg_controller_leaper import ScriptedCPGControllerLeaper
BASE = open(os.path.join(sys.argv[1], "src/models/leaper_v1.xml")).read()
FLOOR = BASE[BASE.index('<geom conaffinity="1" condim="3" material="MatPlane" name="floor"'):]
FLOOR = FLOOR[:FLOOR.index('/>')+2]
OUT = sys.argv[2]

def region_geoms(kind, rng, x0=3.0, x1=9.0):
    g = []
    box = lambda x,y,z,sx,sy,sz,euler="0 0 0": f'<geom type="box" conaffinity="1" condim="3" pos="{x:.3f} {y:.3f} {z:.3f}" size="{sx:.3f} {sy:.3f} {sz:.3f}" euler="{euler}" rgba="0.6 0.5 0.4 1"/>'
    if kind.startswith("rubble"):
        h = float(kind.split("_")[1])
        for _ in range(int((x1-x0)*12)):
            x, y = rng.uniform(x0, x1), rng.uniform(-1.2, 1.2)
            hh = rng.uniform(0.3, 1.0)*h
            g.append(box(x, y, hh/2, rng.uniform(0.04, 0.12), rng.uniform(0.04, 0.12), hh/2, f"0 0 {rng.uniform(0,90):.0f}"))
    elif kind.startswith("step"):
        h = float(kind.split("_")[1])
        g.append(box((x0+40)/2, 0, h/2, (40-x0)/2, 3, h/2))
    elif kind.startswith("slope"):
        deg = float(kind.split("_")[1]); L = 3.0; th = math.radians(deg)
        # ramp up then plateau
        g.append(box(x0 + L*math.cos(th)/2, 0, L*math.sin(th)/2 - 0.05*math.cos(th), L/2, 3, 0.05, f"0 {-deg} 0"))
        top = L*math.sin(th)
        g.append(box(x0 + L*math.cos(th) + 18, 0, top/2, 18, 3, top/2))
    return g

def run(kind, seed, steps=700):
    rng = np.random.default_rng(seed)
    xml = BASE.replace(FLOOR, FLOOR + "\n" + "\n".join(region_geoms(kind, rng)))
    path = os.path.join(OUT, f"leaper_{kind}_{seed}.xml"); open(path, "w").write(xml)
    env = gym.make('Leaper-v1', xml_file=path, healthy_z_range=(0.15, 3.0), max_episode_steps=100000); env.reset(seed=seed)
    c = ScriptedCPGControllerLeaper(env, preset='fast'); c.reset(); u = env.unwrapped
    for t in range(steps):
        _, _, term, _, _ = env.step(c.act()); c.step_phase()
        zz = u.data.xmat[1].reshape(3,3)[2,2]   # torso up-vector z; < 0.3 means tipped over
        if term or zz < 0.3: return dict(crossed=False, fell=True, x=round(u.data.qpos[0],1))
    return dict(crossed=u.data.qpos[0] > 9.0, fell=False, x=round(u.data.qpos[0],1))

kinds = ["flat_0", "rubble_0.02", "rubble_0.05", "rubble_0.08", "step_0.05", "step_0.08", "step_0.12", "slope_8", "slope_15"]
print(f"{'region':<12} crossed  fell  (5 seeds, crossing = past x=9 m)")
for k in kinds:
    rs = [run(k, s) for s in range(5)]
    print(f"{k:<12} {sum(r['crossed'] for r in rs)}/5     {sum(r['fell'] for r in rs)}/5   x_end={[r['x'] for r in rs]}")
