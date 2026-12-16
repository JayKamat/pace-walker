"""75 kg setup summary: what was tried, where it still falls, what a fall looks like."""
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
base = pd.read_csv(D + "hl75_base.csv"); ck = pd.read_csv(D + "hl75_ckpts.csv"); sp = pd.read_csv(D + "hl75_speed.csv")
rows = [("fall-focused walker\n0.8 m/s (start)", base.clean.mean(), len(base))]
for c, g in ck.groupby("ckpt", sort=False):
    it = {548: 500, 1047: 1000, 1546: 1500, 2045: 2000, 2544: 2500, 3043: 3000}[int(c[3:-3])]
    rows.append((f"75 kg fine-tune\niteration {it}", g.clean.mean(), len(g)))
for v, g in sp.groupby("speed_mps"):
    rows.append((f"start walker\n{v} m/s", g.clean.mean(), len(g)))
rows.append(("balance reflex\n(3 settings)", base.clean.mean(), 300))
fig = plt.figure(figsize=(17, 9)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.2])
ax = fig.add_subplot(gs[0, 0])
lab, val, n = zip(*rows)
cols = ["#1f5fd6"] + ["#9467bd"] * 6 + ["#2ca02c"] * 3 + ["#7f7f7f"]
ax.barh(range(len(lab)), [100 * v for v in val], color=cols)
for i, (v, k) in enumerate(zip(val, n)):
    ax.text(100 * v + 0.5, i, f"{100 * v:.0f} %  ({k} runs)", va="center", fontsize=8)
ax.set_yticks(range(len(lab)), lab, fontsize=8); ax.invert_yaxis(); ax.set_xlim(50, 108)
ax.axvline(100, color="k", lw=1, ls=":"); ax.set_xlabel("job A runs with no fall or stall (%)")
ax.set_title("75 kg: nothing tried gets past about 91-95 % clean")
ax = fig.add_subplot(gs[1, 0])
t = np.load(D + "hl75_fall_trace.npz"); L = t["L"]; i = int(t["i"]); sec = (np.arange(len(L)) - i) * 0.02
w = slice(i - 100, i + 5)
ax.plot(sec[w], L[w, 2], color="#1f5fd6", lw=2, label="trunk height above ground (m)")
ax.plot(sec[w], L[w, 3], color="#d62728", lw=2, label="uprightness (1 = level)")
ax.plot(sec[w], np.abs(L[w, 10]), color="#ff7f0e", lw=1.5, ls="--", label="turn command (rad/s)")
ax.axvspan(-0.6, 0, color="#d62728", alpha=0.1); ax.text(-0.3, 1.25, "0.6 s", ha="center", color="#d62728")
ax.set(xlabel="seconds before the fall", ylim=(0, 1.35), title="A typical 75 kg fall: the body sinks and tips in about 0.6 s on a straight\n(the turn command only rises as it drifts off the route); too fast for a stop reflex")
ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)
ax = fig.add_subplot(gs[:, 1])
tile, _, _ = quincy_job("A", "least_cost"); x0, h = start_x(tile, "west"), tile.half_m
ax.imshow(terrain_image(tile), origin="lower", extent=(-h - x0, h - x0, -h, h))
xy = np.load(D + "candidates.npz")["xy_least_cost"]; ax.plot(xy[:, 0], xy[:, 1], color="#1f5fd6", lw=2, label="least-cost route")
allr = pd.concat([base, sp])
e = pd.DataFrame([tuple(x) for r in allr.itertuples() for x in ast.literal_eval(r.events)], columns=["kind", "s", "x", "y"])
ax.scatter(e.x, e.y, marker="x", s=50, color="#d62728", lw=2, label=f"75 kg falls ({len(e)} in {len(allr)} runs)")
ax.plot(*xy[-1], "k*", ms=15); ax.set_xlim(0, 370); ax.set_ylim(-60, 80)
ax.set(xlabel="x east (m)", ylabel="y north (m)", title="Where 75 kg falls: spread along the route")
ax.legend(loc="upper left", fontsize=8)
fig.suptitle("75 kg setup: heavy-lift Go1 with knees holding 174 N·m continuously (HYPOTHETICAL), side packs, job A — SIMULATION ONLY", fontsize=12)
fig.tight_layout(); fig.savefig(D + "hl75_setup.png", dpi=105)
