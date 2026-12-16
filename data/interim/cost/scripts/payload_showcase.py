"""Showcase: our heavy carrier's payload limit against reference lines (production quadrupeds'
published payload ratings, and our first upscaled simulation robot)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

D = "data/interim/cost/"
today = pd.concat([pd.read_csv(D + "acc_today.csv"), pd.read_csv(D + "limit_today.csv")])
cool = pd.concat([pd.read_csv(D + "acc_cool.csv"), pd.read_csv(D + "limit_cool.csv")])
fig, ax = plt.subplots(figsize=(13, 6.4))
# reference lines (vertical: payload)
refs = [
    (6, "#8c564b", "-.", "Our first sim robot: ARC-RL Leaper upscaled to 15 kg, 80 N·m\n(6 kg = 40 % tested; 0 falls on flat, ~1 fall per job A trip)"),
    (14, "#7f7f7f", "--", "Boston Dynamics Spot: 14 kg max payload (vendor spec)"),
    (40, "#2ca02c", "--", "Unitree B2 (60 kg robot): ~40 kg walking payload (vendor spec)"),
]
for x, c, ls, lab in refs:
    ax.axvline(x, color=c, ls=ls, lw=2, label=lab)
for d, name, c, m in ((today, "Our heavy carrier, today's motors (RMD-X15-class, 145 N·m continuous)", "#1f5fd6", "o"),
                      (cool, "Our heavy carrier, cooled knees (174 N·m continuous, HYPOTHETICAL)", "#ff7f0e", "s")):
    g = d.groupby("payload_kg").clean.agg(["mean", "size"])
    ax.plot(g.index, 100 * g["mean"], m + "-", color=c, lw=2.8, ms=6, label=name)
    for kg, r in g.iterrows():
        ax.annotate(f"{100 * r['mean']:.0f}", (kg, 100 * r["mean"]), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8, color=c)
new = pd.concat([pd.read_csv(D + "acc_ck2045.csv"), pd.read_csv(D + "acc_ckpts90.csv").query("ckpt == 'ck_2045.pt'")])
g = new.groupby("payload_kg").clean.agg(["mean", "size"])
ax.plot(g.index, 100 * g["mean"], "D-", color="#d62728", lw=2.8, ms=7,
        label="Our heavy carrier, cooled knees, walker retrained under accurate physics")
for kg, r in g.iterrows():
    ax.annotate(f"{100 * r['mean']:.1f}".rstrip("0").rstrip("."), (kg, 100 * r["mean"]), textcoords="offset points",
                xytext=(14, 6), ha="center", fontsize=8.5, color="#d62728", weight="bold")
for kg, c, txt in ((60, "#1f5fd6", "practical limit\n~60 kg (98 %)"), (85, "#ff7f0e", "practical limit\n~85 kg (97.5 %)")):
    ax.annotate(txt, (kg, 97), xytext=(kg + 3, 55), fontsize=9, color=c, arrowprops=dict(arrowstyle="->", color=c))
ax.set(xlim=(0, 135), ylim=(-5, 108), xlabel="payload carried (kg)",
       ylabel="job A trips (393 m, real lidar terrain) with no fall or stall (%)",
       title="How much can our heavy carrier carry? Against production robots and our first simulation robot")
ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left", framealpha=0.95)
fig.text(0.99, 0.01, "Heavy carrier = Go1 scaled 1.886x (85.5 kg, HYPOTHETICAL), fall-focused walker, accurate physics, side packs, 0.8 m/s. "
         "Vendor ratings are not tested on job A. SIMULATION ONLY.", ha="right", fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(D + "payload_showcase.png", dpi=115)
