import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
def walk(r, c):
    import numpy as np
    from pace.play import PlaySession, quincy_patch
    t = quincy_patch(r, c, 30.0)
    s = PlaySession(robot="leaper_phys", terrain=t)
    for _ in range(600): s.step()
    out = dict(row=r, col=c, falls=s.falls, x_m=float(s.data.qpos[0]), relief_m=float(t.z.max()))
    s.close(); return out
z = np.load("data/raw/quincy/quincy_600m.npz")["z"]
gy, gx = np.gradient(z); sl = np.degrees(np.arctan(np.hypot(gx, gy)))
cells = [(r, c) for r in range(0, 571, 60) for c in range(0, 571, 60)]
rows = Parallel(n_jobs=8)(delayed(walk)(r, c) for r, c in cells)
df = pd.DataFrame(rows)
df["slope_deg"] = [sl[r:r+31, c:c+31].mean() for r, c in cells]
df["slope_p90"] = [np.percentile(sl[r:r+31, c:c+31], 90) for r, c in cells]
df.to_csv(sys.argv[1], index=False); print(df.describe().round(2)); print((df.falls==0).mean())
