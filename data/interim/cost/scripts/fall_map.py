"""Map: where the fall-focused walker still falls (40-50 kg), global vs lidar-refined route, with a goal close-up."""
import ast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pace.play import quincy_job
from pace.sim.go1 import start_x
from pace.sim.heightfield import terrain_image

D = "data/interim/cost/"
tile, _, _ = quincy_job("A", "least_cost"); x0, h = start_x(tile, "west"), tile.half_m
g = np.load(D + "candidates.npz")["xy_least_cost"]; r = np.load(D + "refined.npz")["xy_least_cost_lidar"]
ev = lambda f: pd.DataFrame([tuple(e) for x in pd.read_csv(D + f).query("payload_kg <= 50").itertuples()  # noqa: E731
                             for e in ast.literal_eval(x.events)], columns=["kind", "s", "x", "y"])
eg, er = ev("zf_confirm.csv"), ev("zf_refined.csv")
img = terrain_image(tile)
fig, ax = plt.subplots(1, 2, figsize=(16, 7.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
for a, lim in ((ax[0], (0, 370, -40, 60)), (ax[1], (340, 365, -10, 15))):
    a.imshow(img, origin="lower", extent=(-h - x0, h - x0, -h, h))
    a.plot(g[:, 0], g[:, 1], color="#1f5fd6", lw=2, label="2 m-grid route")
    a.plot(r[:, 0], r[:, 1], color="#ff7f0e", lw=2, ls="--", label="0.5 m lidar re-plan")
    a.scatter(eg.x, eg.y, marker="x", s=60, color="#d62728", lw=2, label=f"falls on 2 m route ({len(eg)} in 600 runs)")
    a.scatter(er.x, er.y, marker="o", s=50, facecolors="none", edgecolors="#ffdd00", lw=2, label=f"falls on re-plan ({len(er)} in 300 runs)")
    a.plot(*g[-1], "k*", ms=16); a.set_xlim(lim[:2]); a.set_ylim(lim[2:])
ax[0].set_title("Fall-focused walker, 40-50 kg, job A: remaining falls are spread out")
ax[1].set_title("Goal close-up: the 2 m route crosses a 20-28° drop\n(red/yellow ground); the lidar re-plan goes around it")
ax[0].legend(loc="upper left", fontsize=8); ax[0].set(xlabel="x east (m)", ylabel="y north (m)"); ax[1].set(xlabel="x east (m)")
fig.suptitle("Heavy-lift Go1 (HYPOTHETICAL), side packs, 0.7 m/s — SIMULATION ONLY", fontsize=12)
fig.tight_layout(); fig.savefig(D + "fall_map.png", dpi=105)
