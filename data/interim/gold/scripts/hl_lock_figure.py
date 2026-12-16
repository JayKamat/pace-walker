"""Figure for the payload lock-in: clean runs vs payload, map of fall/stall spots, knee heat."""
import ast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pace.play import quincy_job
from pace.sim.go1 import start_x
from pace.sim.heightfield import terrain_image

G = "data/interim/gold/"
d = pd.concat([pd.read_csv(G + f) for f in ("hl_payload_lock.csv", "hl_payload_confirm.csv", "hl_payload_confirm45.csv")])
d = d.drop_duplicates(["payload_kg", "speed_mps", "seed"], keep="last")  # seeds 0-9 were re-run
tile, rxy, _ = quincy_job("A", "least_cost"); rxy = np.asarray(rxy)
fig = plt.figure(figsize=(16, 9.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25])
ax = fig.add_subplot(gs[0, 0])
for v, c in ((0.7, "#3b7dd8"), (0.8, "#e07b39")):
    g = d[d.speed_mps == v].groupby("payload_kg").clean.agg(["mean", "size"])
    ax.plot(g.index, 100 * g["mean"], "o-", color=c, lw=2, label=f"{v} m/s")
    for kg, r in g.iterrows():
        ax.annotate(f"{int(r['size'])}", (kg, 100 * r["mean"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=c)
ax.axvspan(39, 46, color="#2a9d4a", alpha=0.12); ax.text(42.5, 8, "locked:\n45 kg", ha="center", color="#2a7d3a", fontsize=10, weight="bold")
ax.set(xlabel="payload (kg, side packs)", ylabel="runs with 0 falls and 0 stalls (%)", ylim=(-5, 108),
       title="Job A, least-cost route: share of clean runs\n(small numbers = runs; each seed has its own sensor noise)")
ax.legend(title="forward speed"); ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[:, 1])
img = terrain_image(tile)
x0, h = start_x(tile, "west"), tile.half_m  # route / robot frame: x = tile x - x0
ax.imshow(img, origin="lower", extent=(-h - x0, h - x0, -h, h))
ax.plot(rxy[:, 0], rxy[:, 1], color="#1f5fd6", lw=2, label="least-cost route")
s75 = pd.read_csv(G + "hl75_speed.csv"); s75 = s75[s75.speed_mps == 0.8]
ev = pd.DataFrame([e for r in s75.itertuples() for e in ast.literal_eval(r.events)], columns=["kind", "s", "x", "y"])
for k, mk, c in (("fall", "x", "#d62728"), ("stall", "o", "#ff9f1c")):
    e = ev[ev.kind == k]; ax.scatter(e.x, e.y, marker=mk, s=40, color=c, lw=1.5, facecolors="none" if mk == "o" else c, label=f"75 kg {k}s (10 runs)")
ax.plot(*rxy[0], "s", color="k", ms=9); ax.plot(*rxy[-1], "*", color="k", ms=14)
ax.set(title="Where 75 kg fails (45 kg: none in 60 runs, 30 seeds x 2 speeds)", xlabel="x east (m)", ylabel="y north (m)")
ax.legend(loc="upper left", fontsize=8)

ax = fig.add_subplot(gs[1, 0])
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rxy, axis=0), axis=1))]
for f, kg, c in (("hl75_diag.npz", 75, "#d62728"), ("hl45_diag.npz", 45, "#2a9d4a")):
    L = np.load(G + f)["log"]; idx = np.argmin(((L[:, None, :2] - rxy[None]) ** 2).sum(-1), axis=1)
    knees = L[:, 4:16][:, [2, 5, 8, 11]].max(1)
    ax.plot(s[idx][::20], knees[::20], color=c, lw=1, label=f"{kg} kg: hottest knee")
ax.axhline(145, color="k", ls="--", lw=1); ax.text(2, 147, "rated 145 N·m: above it the motor is held to 145", fontsize=8)
dense = np.linspace(0, s[-1], 800); px = np.interp(dense, s, rxy[:, 0]); py = np.interp(dense, s, rxy[:, 1])
z = tile.height_at(px + x0, py); a2 = ax.twinx(); a2.fill_between(dense, z - z.min(), color="#888", alpha=0.18)
a2.set_ylabel("ground height along route (m)", color="#666"); a2.set_ylim(0, 3 * (z.max() - z.min()))
ax.set(xlabel="meters along the route", ylabel="knee RMS torque (N·m, 30 s)", ylim=(50, 165),
       title="Why: at 75 kg the knees overheat in the first 30 m and stay limited")
ax.legend(loc="lower right"); ax.grid(alpha=0.3)
fig.suptitle("Heavy-lift Go1 (HYPOTHETICAL 85.5 kg robot), best walker, side packs: highest payload with 0 falls and 0 stalls  —  SIMULATION ONLY, PRELIMINARY", fontsize=12)
fig.tight_layout(); fig.savefig(G + "hl_payload_lock.png", dpi=110)
