"""Figure: candidate routes, reliability vs payload, $ per kg delivered, cooled-motor what-if."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, "data/interim/cost/scripts")
from cost_model import per_trip  # noqa: E402

from pace.play import quincy_job  # noqa: E402
from pace.sim.go1 import start_x  # noqa: E402
from pace.sim.heightfield import terrain_image  # noqa: E402

D = "data/interim/cost/"
P = yaml.safe_load(open(D + "prices_estimate.yaml"))
key = ["candidate", "payload_kg", "speed_mps", "seed"]
DROP = ["climb100"]  # leaves the simulated corridor west of the start (walks off the terrain)
base = pd.concat([pd.read_csv(D + f) for f in ("sweep.csv", "confirm.csv", "confirm08.csv", "zero100.csv")]).drop_duplicates(key, keep="last")
base = base[~base.candidate.isin(DROP)]
empty = pd.read_csv(D + "empty.csv")
wi = {145: base[(base.speed_mps == 0.7) & base.candidate.isin(["least_cost", "risk300"])]}
wi[174] = pd.concat([pd.read_csv(D + "whatif174.csv"), pd.read_csv(D + "whatif174_100.csv")])
wi[203] = pd.read_csv(D + "whatif203.csv")
cand = np.load(D + "candidates.npz"); names = [str(x) for x in cand["names"]]; stats = cand["stats"]
cols = dict(zip(names, ["#7f7f7f", "#9467bd", "#1f5fd6", "#2ca02c", "#17becf", "#ff7f0e", "#d62728", "#8c564b"]))

fig = plt.figure(figsize=(17, 10.5)); gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
ax = fig.add_subplot(gs[:, 0])
tile, _, _ = quincy_job("A", "least_cost"); x0, h = start_x(tile, "west"), tile.half_m
ax.imshow(terrain_image(tile), origin="lower", extent=(-h - x0, h - x0, -h, h))
clean45 = base[(base.payload_kg == 45)].groupby("candidate").clean.mean()
for n, st in zip(names, stats):
    if n in DROP:
        continue
    xy = cand[f"xy_{n}"]
    ax.plot(xy[:, 0], xy[:, 1], color=cols[n], lw=2.2,
            label=f"{n}: {st[0]:.0f} m, climb {st[1]:.1f} m, 45 kg clean {100 * clean45.get(n, np.nan):.0f} %")
ax.plot(0, 0, "ks", ms=9); ax.plot(*cand["xy_least_cost"][-1], "k*", ms=15)
ax.set(xlabel="x east (m)", ylabel="y north (m)", title="Job A: 6 candidate routes planned on the lidar map\n(a 7th, climb-averse 562 m route left the simulated corridor)")
ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9)

ax = fig.add_subplot(gs[0, 1])
for n in ("least_cost", "risk300", "risk1000", "climb10", "climb30", "risk30", "shortest"):
    g = base[base.candidate == n].groupby(["payload_kg", "speed_mps"]).clean.mean().groupby("payload_kg").max()
    ax.plot(g.index, 100 * g.values, "o-", color=cols[n], label=n, lw=1.8, ms=4)
ax.set(xlabel="payload (kg, side packs)", ylabel="clean runs, best speed (%)", ylim=(-5, 105),
       title="Today's motors: reliability by route\n(clean = 0 falls and 0 stalls; 10-100 noisy runs each)")
ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)

ax = fig.add_subplot(gs[0, 2])
for nm, c in ((145, "#d62728"), (174, "#ff7f0e"), (203, "#2ca02c")):
    g = wi[nm].groupby(["payload_kg", "candidate"]).clean.mean().groupby("payload_kg").max()
    lab = "today: 145 N·m rated" if nm == 145 else f"what-if: {nm} N·m rated (+{round(100 * (nm / 145 - 1))} %)"
    ax.plot(g.index, 100 * g.values, "o-", color=c, lw=2, label=lab)
ax.set(xlabel="payload (kg)", ylabel="clean runs (%), 0.7 m/s, best route", ylim=(-5, 105),
       title="What-if: knee motors that hold more torque\ncontinuously (better cooling), HYPOTHETICAL")
ax.grid(alpha=0.3); ax.legend(fontsize=8)

ax = fig.add_subplot(gs[1, 1:])
for nm, ls in ((145, "-"), (174, "--")):
    data = wi[nm][wi[nm].payload_kg.isin([40, 45, 50, 55, 60, 65, 70, 75, 80])]
    data = data.groupby("payload_kg").filter(lambda x: len(x) >= 80).assign(candidate="safe pair")  # least_cost + risk300 pooled, 0.7 m/s
    emp = empty[empty.candidate.isin(["least_cost", "risk300"])].assign(candidate="safe pair")
    for cf, c in ((500, "#2ca02c"), (2000, "#1f5fd6"), (10000, "#d62728")):
        g = per_trip(data, emp, {**P, "fall_usd": cf})
        best = g[g.runs >= 20].sort_values("payload_kg")
        ax.plot(best.payload_kg, best.usd_per_kg, ls, marker="o", color=c, lw=2, ms=4,
                label=f"{'today' if nm == 145 else 'cooled +20 %'}, fall costs ${cf:,}")
ax.set(xlabel="payload per trip (kg)", ylabel="$ per kg delivered over job A (one way, plus empty walk back)",
       yscale="log", title="$ per kg delivered, 0.7 m/s, safest routes (ESTIMATE prices; 80+ runs per point)")
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8, ncol=2)
fig.suptitle("PACE cost per job, heavy-lift Go1 (HYPOTHETICAL 85.5 kg robot) with the best walker  —  SIMULATION ONLY, PRELIMINARY", fontsize=12)
fig.tight_layout(); fig.savefig(D + "cost_routes.png", dpi=105)
