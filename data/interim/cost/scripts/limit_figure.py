"""Load limit with accurate physics: clean trips, time and motor heat vs payload, both robots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

D = "data/interim/cost/"
today = pd.concat([pd.read_csv(D + "acc_today.csv"), pd.read_csv(D + "limit_today.csv")])
cool = pd.concat([pd.read_csv(D + "acc_cool.csv"), pd.read_csv(D + "limit_cool.csv")])
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
for d, name, c, rated in ((today, "today's motors (145 N·m continuous)", "#1f5fd6", 145),
                          (cool, "cooled knees (174 N·m, HYPOTHETICAL)", "#ff7f0e", 174)):
    g = d.groupby("payload_kg").agg(clean=("clean", "mean"), n=("clean", "size"), t=("time_min", "mean"),
                                    falls=("falls", "mean"), heat=("peak_rms_nm", "mean"))
    ax[0].plot(g.index, 100 * g.clean, "o-", color=c, lw=2.5, label=name)
    for kg, r in g.iterrows():
        ax[0].annotate(f"{100 * r.clean:.0f}", (kg, 100 * r.clean), textcoords="offset points", xytext=(0, 7),
                       ha="center", fontsize=8, color=c)
    ax[1].plot(g.index, g.falls, "o-", color=c, lw=2, label=name)
    ax[2].plot(g.index, g.heat, "o-", color=c, lw=2, label=name)
    ax[2].axhline(rated, color=c, ls=":", lw=1)
ax[0].axhspan(99, 101, color="#2ca02c", alpha=0.12); ax[0].text(112, 101.5, "99-100 % band", color="#2a7d3a", fontsize=8)
ax[0].set(xlabel="payload (kg)", ylabel="job A trips with no fall or stall (%)", ylim=(-5, 105),
          title="Load limit: about 60 kg on today's motors,\nabout 85 kg with cooled knees (96-98 % clean)")
ax[1].set(xlabel="payload (kg)", ylabel="falls per trip", yscale="symlog", title="Falls per trip (log scale)\npast the limit the robot can no longer stand")
ax[2].set(xlabel="payload (kg)", ylabel="hottest joint, peak running RMS torque (N·m)",
          title="Why: the knees hit their continuous limit (dotted)\nand are held to it for the rest of the job")
for a in ax:
    a.grid(alpha=0.3); a.legend(fontsize=8)
fig.suptitle("Heavy-lift Go1 (HYPOTHETICAL 85.5 kg), fall-focused walker, accurate physics, job A least-cost, 0.8 m/s, side packs; 100-200 trips per point — SIMULATION ONLY", fontsize=11)
fig.tight_layout(); fig.savefig(D + "load_limit.png", dpi=110)
