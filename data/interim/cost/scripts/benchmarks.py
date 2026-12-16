"""Reference robots vs our HYPOTHETICAL heavy carrier: average power and energy per km per kg.
Published figures (ESTIMATE: maker or reseller spec sheets; runtime-average power =
battery / runtime, so it includes standing and sensing time):
  Spot          564 Wh, ~90 min typical (Boston Dynamics support: Spot specifications); 14 kg payload
  ANYmal D      932.4 Wh, 90-120 min (ANYbotics technical specifications); ~15 kg payload
  Unitree B2    2.25 kWh, >4 h and >15 km with 20 kg (Unitree via resellers); 60 kg robot
Ours: measured in sim with power_model.PowerModel (patch_energy runs).
uv run python benchmarks.py <runs_with_features.csv> <out.png> <out.csv>"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REF = [  # name, robot kg, payload kg, avg W (low, high), Wh per km (None if no distance given)
    ("Spot", 32.7, 14, 564 / 1.5, 564 / 1.5, None),
    ("ANYmal D", 50.0, 15, 932.4 / 2.0, 932.4 / 1.5, None),
    ("Unitree B2, 20 kg", 60.0, 20, None, 2250 / 4.0, 2250 / 15),
]

if __name__ == "__main__":
    r = pd.read_csv(sys.argv[1])
    c = r[~r.fell & ~r.stalled & (r.rocks == "none") & (r.speed_cmd == 0.8)]
    rows = [dict(robot=n, robot_kg=m, payload_kg=p, avg_w_low=lo, avg_w_high=hi,
                 wh_per_km=wk, wh_per_km_kg=None if wk is None else wk / (m + p), source="spec sheet")
            for n, m, p, lo, hi, wk in REF]  # fmt: skip
    for kg, t in c.groupby("payload_kg"):
        w = (t.E_electric / t.time_s).mean()
        wk = (t.E_electric / t.dist_m).mean() / 3.6
        rows.append(dict(robot=f"ours (sim), {kg:.0f} kg", robot_kg=85.5, payload_kg=kg, avg_w_low=w,
                         avg_w_high=w, wh_per_km=wk, wh_per_km_kg=wk / (85.5 + kg),
                         source="SIMULATION, power model ESTIMATE"))
    b = pd.DataFrame(rows)
    b.to_csv(sys.argv[3], index=False)
    print(b.round(2).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    col = ["#bab0ac" if s == "spec sheet" else "#e15759" for s in b.source]
    hi = b.avg_w_high
    ax[0].barh(b.robot, hi, color=col)
    for i, (lo, h) in enumerate(zip(b.avg_w_low, hi)):
        ax[0].text(h, i, f" {h:,.0f} W" if pd.isna(lo) or lo == h else f" {lo:,.0f}-{h:,.0f} W",
                   va="center", fontsize=8)
    ax[0].set(xlabel="average power (W): battery / runtime for references, walking for ours",
              title="Average power draw")
    k = b.dropna(subset=["wh_per_km_kg"])
    ax[1].barh(k.robot, k.wh_per_km_kg, color=[c for c, v in zip(col, b.wh_per_km_kg) if pd.notna(v)])
    for i, v in enumerate(k.wh_per_km_kg):
        ax[1].text(v, i, f" {v:.2f}", va="center", fontsize=8)
    ax[1].set(xlabel="Wh per km per kg moved (robot + payload)", title="Energy per km per kg")
    fig.suptitle("Grey: published specs (ESTIMATE). Red: our HYPOTHETICAL heavy carrier, SIMULATION ONLY", fontsize=10)
    fig.tight_layout(); fig.savefig(sys.argv[2], dpi=120)
