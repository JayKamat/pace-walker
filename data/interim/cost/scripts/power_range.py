"""Power, range and $ per job vs forward speed at one payload (job A least-cost, noisy seeds).
Electrical power = joint mechanical energy / drive_efficiency / time (ASSUMPTION efficiency);
range = usable battery / kWh per km (loaded). uv run python power_range.py <walks.csv> <empty.csv> <prices.yaml> <out_prefix>"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

sys.path.insert(0, "data/interim/cost/scripts")
from cost_model import per_trip  # noqa: E402

walks, empty = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
P = yaml.safe_load(open(sys.argv[3])); out = sys.argv[4]
w = walks.assign(candidate="x"); e = empty[empty.candidate == "least_cost"].assign(candidate="x")
g = pd.concat([per_trip(w[w.speed_mps == v], e[e.speed_mps == v], P) for v in sorted(w.speed_mps.unique())])
usable = P["battery_kwh"] * (1 - P["reserve_frac"])
w["kwh_e"] = w.energy_j / 3.6e6 / P["drive_efficiency"]
w["watts"] = w.kwh_e * 1000 / (w.time_min / 60)
w["kwh_per_km"] = w.kwh_e / (w.walked_m / 1000)
s = w.groupby(["payload_kg", "speed_mps"]).agg(runs=("seed", "size"), clean=("clean", "mean"),
      falls=("falls", "sum"), stalls=("stalls", "sum"), time_min=("time_min", "mean"),
      watts=("watts", "mean"), kwh_per_km=("kwh_per_km", "mean"), peak=("peak_rms_nm", "mean")).reset_index()
s["range_km"] = usable / s.kwh_per_km
back = e.groupby("speed_mps").energy_j.mean() / 3.6e6 / P["drive_efficiency"]
s["kwh_round_trip"] = s.kwh_per_km * w.route_m.iloc[0] / 1000 + s.speed_mps.map(back)
s["trips_per_charge"] = (usable / s.kwh_round_trip).astype(int)
s = s.merge(g[["payload_kg", "speed_mps", "usd_trip", "usd_per_kg", "usd_time", "usd_energy", "usd_fall"]],
            on=["payload_kg", "speed_mps"])
# falls look speed-independent here, so price them with the payload's pooled rate (all speeds)
pool = w.groupby("payload_kg").falls.mean()
s["falls_per_trip_pooled"] = s.payload_kg.map(pool)
s["usd_trip_pooled"] = s.usd_time + s.usd_energy + s.falls_per_trip_pooled * P["fall_usd"]
s["usd_per_kg_pooled"] = s.usd_trip_pooled / s.payload_kg
# B2-calibrated range (ESTIMATE): Unitree B2 >15 km with 20 kg on 2.25 kWh -> 1.875 Wh per km per kg
s["range_km_b2cal"] = usable * 1000 / (1.875 * (85.5 + s.payload_kg))
s.to_csv(out + ".csv", index=False)
print(s.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
for kg, t in s.groupby("payload_kg"):
    lab = f"{kg:.0f} kg"
    ax[0].plot(t.speed_mps, 100 * t.clean, "o-", label=lab)
    ax[1].plot(t.speed_mps, t.watts, "o-", label=lab)
    l, = ax[2].plot(t.speed_mps, t.range_km, "o-", label=f"{lab}, from sim energy")
    ax[2].plot(t.speed_mps, t.range_km_b2cal, "s--", color=l.get_color(), label=f"{lab}, B2-calibrated")
    ax[3].plot(t.speed_mps, t.usd_per_kg_pooled, "o-", label=f"{lab} ({100 * t.falls_per_trip_pooled.iloc[0]:.1f} % falls/trip)")
for a, (y, ttl) in zip(ax, (("runs with no fall or stall (%)", "Reliability"),
                            ("average electrical power (W)", "Power draw (ESTIMATE)"),
                            ("km per charge, loaded (ESTIMATE)", f"Range on a {P['battery_kwh']} kWh battery, {100 * P['reserve_frac']:.0f} % reserve"),
                            ("$ per kg delivered (job A, ESTIMATE)", "Cost (falls priced at the pooled rate)"))):
    a.set(xlabel="forward speed (m/s)", ylabel=y, title=ttl); a.grid(alpha=0.3); a.legend(fontsize=8)
fig.suptitle("Heavy-lift Go1 (HYPOTHETICAL), fall-focused walker (2.5 % of trips still fall), side packs, job A least-cost route — SIMULATION ONLY", fontsize=12)
fig.tight_layout(); fig.savefig(out + ".png", dpi=110)
