"""Blind vs lidar-aware heavy carrier: job A clean trips and rocky-patch falls."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = "data/interim/cost/"
j = pd.read_csv(D + "lidar_eval_jobA.csv").groupby(["walker", "payload_kg"]).clean.agg(["mean", "size"])
p = pd.read_csv(D + "lidar_eval_patches.csv")
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[1, 1.4]))
for w, c, lab in (("blind", "#7f7f7f", "blind walker (best so far)"), ("lidar", "#d62728", "lidar-aware walker (height scan)")):
    g = j.loc[w]
    ax[0].plot(g.index, 100 * g["mean"], "o-", color=c, lw=2.8, ms=7, label=lab)
    for kg, r in g.iterrows():
        ax[0].annotate(f"{100 * r['mean']:.1f}".rstrip("0").rstrip("."), (kg, 100 * r["mean"]), textcoords="offset points",
                       xytext=(0, 8 if w == "lidar" else -15), ha="center", fontsize=9, color=c, weight="bold")
ax[0].set(xlabel="payload (kg)", ylabel="job A trips with no fall or stall (%)", ylim=(30, 105), xticks=[90, 100, 110],
          title="Job A (393 m real lidar terrain), 150 trips per point")
ax[0].legend(loc="lower left"); ax[0].grid(alpha=0.3)
order = ["none", "0.15 m x 0.3/m2", "0.2 m x 0.5/m2"]
names = {"none": "no extra rocks", "0.15 m x 0.3/m2": "rock fields up to 15 cm", "0.2 m x 0.5/m2": "dense rock fields up to 20 cm"}
kgs = sorted(p.payload_kg.unique()); x = np.arange(len(order) * len(kgs)); wdt = 0.38
f = p.groupby(["rocks", "payload_kg", "walker"]).fell.mean()
for k, (w, c) in enumerate((("blind", "#7f7f7f"), ("lidar", "#d62728"))):
    vals = [100 * f[(r, kg, w)] for r in order for kg in kgs]
    ax[1].bar(x + (k - 0.5) * wdt, vals, wdt, color=c, label=w)
ax[1].set_xticks(x, [f"{names[r]}\n{kg:g} kg" if i == 1 else f"\n{kg:g} kg" for r in order for i, kg in enumerate(kgs)], fontsize=8)
ax[1].set(ylabel="20 s walks that fell (%)", title="60 held-out Quincy patches (steep ground included), with lidar noise and made-up rock clusters")
ax[1].legend(); ax[1].grid(axis="y", alpha=0.3)
fig.suptitle("Seeing the ground: lidar height scan in the walker's inputs. Heavy carrier with cooled knees (HYPOTHETICAL), side packs, 0.8 m/s, accurate physics. SIMULATION ONLY", fontsize=11)
fig.tight_layout(); fig.savefig(D + "lidar_vs_blind.png", dpi=110)
