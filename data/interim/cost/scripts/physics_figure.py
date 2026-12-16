"""Before / after the contact-solver fix: clean trips vs payload (fall-focused walker, job A)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

D = "data/interim/cost/"
pre = pd.concat([pd.read_csv(D + f) for f in ("zf_jobA.csv", "zf_confirm.csv")])
pre = pre[pre.speed_mps == 0.7].drop_duplicates(["payload_kg", "seed"]).groupby("payload_kg").clean.agg(["mean", "size"])
pre75 = pd.read_csv(D + "hl75_base.csv").clean.agg(["mean", "size"])
acc = pd.read_csv(D + "acc_today.csv").groupby("payload_kg").clean.agg(["mean", "size"])
cool = pd.read_csv(D + "acc_cool.csv").groupby("payload_kg").clean.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(11, 5.6))
ax.plot(pre.index, 100 * pre["mean"], "o--", color="#999", lw=2, label="before: 1-iteration contact solver (today's motors, 0.7 m/s)")
ax.plot([75], [100 * pre75["mean"]], "s", color="#999", ms=9, label="before: cooled knees, 75 kg")
ax.plot(acc.index, 100 * acc["mean"], "o-", color="#1f5fd6", lw=2.5, label="accurate physics: today's motors (145 N·m continuous)")
ax.plot(cool.index, 100 * cool["mean"], "s-", color="#ff7f0e", lw=2.5, label="accurate physics: cooled knees (174 N·m, HYPOTHETICAL)")
for d, c in ((acc, "#1f5fd6"), (cool, "#ff7f0e")):
    for kg, r in d.iterrows():
        ax.annotate(f"{int(round(r['mean'] * r['size']))}/{int(r['size'])}", (kg, 100 * r["mean"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=c)
ax.axhline(100, color="k", lw=0.8, ls=":")
ax.set(xlabel="payload in side packs (kg)", ylabel="job A trips with no fall or stall (%)", ylim=(70, 103),
       title="Most falls were a simulator shortcut: with an accurate contact solver,\n45 kg on today's motors had no falls in 200 trips; 65-85 kg with cooled knees 96-99.5 %")
ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="lower left")
fig.text(0.99, 0.01, "Heavy-lift Go1 (HYPOTHETICAL 85.5 kg), fall-focused walker, least-cost route, 0.8 m/s unless noted. SIMULATION ONLY.",
         ha="right", fontsize=8, color="#555")
fig.tight_layout(); fig.savefig(D + "physics_fix.png", dpi=115)
