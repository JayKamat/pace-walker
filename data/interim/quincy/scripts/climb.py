import json, sys, math, itertools, numpy as np
from joblib import Parallel, delayed
D = math.pi / 180
def trial(slope, payload, cfg, seed=0, steps=600):
    from pace.play import PlaySession
    from pace.sim.heightfield import synth_tile
    t = synth_tile(slope_deg=slope, size_m=20.0, seed=seed, roughness_m=0.02)
    s = PlaySession(cfg.get("preset", "medium"), payload, seed, robot="leaper_phys", terrain=t, balance=cfg.get("bal", False))
    c = s.ctrl
    c.kp = cfg.get("kp", 0.8); c.kd = cfg.get("kd", 0.15)
    if "duty" in cfg: c.duty = cfg["duty"]
    if "hip" in cfg: c.hip_amp = cfg["hip"] * D
    if "push" in cfg: c.front_push = cfg["push"] * D
    if "knee" in cfg: c.knee_flex = cfg["knee"] * D
    if "ankle" in cfg: c.ankle_mag = cfg["ankle"] * D
    if "freq" in cfg: c.freq = cfg["freq"]; c.phase_dt = 2 * math.pi * c.freq * c.dt
    x = 0.0; xs = []
    for _ in range(steps):
        s.step(); xs.append(s.data.qpos[0])
    falls = s.falls; s.close()
    # forward progress: last x (resets go back to 0, so use max reached)
    return dict(x=round(float(max(xs)), 2), falls=falls)
base = {"kp": 0.8}
cands = {
 "stock": {}, "bal": {"bal": True},
 "kp1.6": {"kp": 1.6}, "kp3": {"kp": 3.0}, "kp1.6_bal": {"kp": 1.6, "bal": True}, "kp3_bal": {"kp": 3.0, "bal": True},
 "slow": {"preset": "slow"}, "fast": {"preset": "fast"}, "fast_kp1.6": {"preset": "fast", "kp": 1.6},
 "duty0.7": {"duty": 0.7}, "hip20": {"hip": 20}, "hip20_kp1.6": {"hip": 20, "kp": 1.6}, "push40": {"push": 40}, "push10": {"push": 10},
 "knee-70": {"knee": -70}, "freq1.8_hip20": {"freq": 1.8, "hip": 20}, "freq1.8_hip20_kp1.6": {"freq": 1.8, "hip": 20, "kp": 1.6},
}
slopes = [0, 4, 8, 12]
jobs = [(sl, pl, name) for sl in slopes for pl in (0.0, 0.4) for name in cands]
res = Parallel(n_jobs=8)(delayed(trial)(sl, pl, cands[name]) for sl, pl, name in jobs)
rows = [dict(slope=sl, payload=pl, cfg=name, **r) for (sl, pl, name), r in zip(jobs, res)]
json.dump(rows, open(sys.argv[1], "w"))
import pandas as pd
d = pd.DataFrame(rows)
print(d.pivot_table(index="cfg", columns=["payload", "slope"], values="x").round(1).to_string())
print(d.pivot_table(index="cfg", columns=["payload", "slope"], values="falls").to_string())
