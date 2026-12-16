"""Simple cost-vs-payload picture: what does it cost to deliver 300 kg over job A, by load per trip.
Bars = expected $ for the whole job (trips x cost per trip, falls priced at $2,000); label = trips and
share of trips with no fall. Today's motors vs the cooled-knee what-if. Same data as cost_routes.png."""
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, "data/interim/cost/scripts")
from cost_model import per_trip  # noqa: E402

D = "data/interim/cost/"; CARGO = 300; YMAX = 1400  # bars above this are cut and marked with an arrow
P = yaml.safe_load(open(D + "prices_estimate.yaml"))
key = ["candidate", "payload_kg", "speed_mps", "seed"]
safe = ["least_cost", "risk300"]
b = pd.concat([pd.read_csv(D + f) for f in ("sweep.csv", "confirm.csv", "confirm08.csv", "zero100.csv")]).drop_duplicates(key, keep="last")
b = b[b.candidate.isin(safe) & (b.speed_mps == 0.7)].assign(candidate="x")
w = pd.concat([pd.read_csv(D + "whatif174.csv"), pd.read_csv(D + "whatif174_100.csv")])
w = w[w.candidate == "least_cost"].assign(candidate="x")
e = pd.read_csv(D + "empty.csv"); e = e[e.candidate.isin(safe)].assign(candidate="x")
rows = []
for name, data in (("today", b), ("cooled", w)):
    g = per_trip(data, e, P); g = g[g.runs >= 80]
    for r in g.itertuples():
        t = math.ceil(CARGO / r.payload_kg)
        rows.append(dict(motors=name, kg=int(r.payload_kg), trips=t, ok=r.clean_frac,
                         time=t * r.usd_time, energy=t * r.usd_energy, falls=t * r.usd_fall,
                         hours=t * r.hours))
T = pd.DataFrame(rows)
T.to_csv(D + "cost_simple.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True, gridspec_kw=dict(width_ratios=[6, 5]))
for ax, (name, title) in zip(axes, (("today", "Today's knee motors (145 N·m continuous)"),
                                     ("cooled", "What-if: knees hold 20 % more torque (better cooling)"))):
    t = T[T.motors == name].sort_values("kg"); x = np.arange(len(t))
    ax.bar(x, t.time, color="#4c78a8", label="robot + operator time")
    ax.bar(x, t.energy, bottom=t.time, color="#f2c14e", label="electricity")
    ax.bar(x, t.falls, bottom=t.time + t.energy, color="#e45756", label="falls (expected, $2,000 each)")
    tot = t.time + t.energy + t.falls
    best = tot.values.argmin()
    for i, (r, v) in enumerate(zip(t.itertuples(), tot)):
        top = min(v, YMAX)
        ax.text(i, top + 25, f"${v:,.0f}" + (" ↑" if v > YMAX else ""), ha="center", fontsize=12,
                weight="bold" if i == best else None, color="#1a7f37" if i == best else "k")
        ok = f"{100 * r.ok:.1f}".rstrip("0").rstrip(".")
        ax.text(i, -0.07, f"{r.trips} trips\n{ok} % of trips\nwith no fall or stall", ha="center", va="top",
                fontsize=9, transform=ax.get_xaxis_transform())
    ax.add_patch(plt.Rectangle((best - 0.45, 0), 0.9, tot.values[best], fill=False, ec="#1a7f37", lw=3))
    ax.text(best, tot.values[best] + 110, "cheapest", ha="center", color="#1a7f37", fontsize=10)
    ax.set_ylim(0, YMAX + 120)
    ax.set_xticks(x, [f"{k} kg" for k in t.kg], fontsize=11)
    ax.set_title(title, fontsize=12); ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel(f"expected cost to deliver {CARGO} kg over job A ($)", fontsize=11)
axes[0].legend(loc="upper left", fontsize=9)
fig.suptitle(f"Cost to move {CARGO} kg along job A (393 m, there and back per trip), by load per trip — lower is better\n"
             "Heavy-lift Go1, HYPOTHETICAL robot; SIMULATION ONLY; ESTIMATE prices; 0.7 m/s on the safest routes",
             fontsize=12)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(D + "cost_simple.png", dpi=110)
print(T.assign(total=T.time + T.energy + T.falls).round(1).to_string(index=False))
