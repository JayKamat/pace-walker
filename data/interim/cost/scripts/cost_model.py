"""Cost per job (PROTOTYPE of the configs/metrics.yaml formula, waits for pace.cost):

    cost_per_job = trips x (hours x (robot + operator) + kWh x price) + falls x C_fall
    trips = ceil(cargo_kg / payload_per_trip_kg)

Per trip: the loaded walk (simulated, mean over noisy seeds) + the empty walk back (simulated on
the same route at 0 kg, forward direction: ESTIMATE of the return leg) + operator assists
(falls and stalls x assist_min). uv run python cost_model.py <sweep.csv> <empty.csv> <prices.yaml> <out.csv>"""
import math
import sys

import pandas as pd
import yaml


def per_trip(sweep, empty, P):
    robot_h = P["robot_price_usd"] / P["robot_life_hours"] * (1 + P["robot_upkeep_frac"])
    rate_h = robot_h + P["operator_usd_per_hour"]
    back = empty.groupby("candidate").agg(back_min=("time_min", "mean"), back_j=("energy_j", "mean"))
    g = sweep.groupby(["candidate", "payload_kg", "speed_mps"]).agg(
        runs=("seed", "size"), time_min=("time_min", "mean"), falls=("falls", "mean"),
        stalls=("stalls", "mean"), clean_frac=("clean", "mean"), energy_j=("energy_j", "mean"),
        route_m=("route_m", "first")).reset_index().join(back, on="candidate")
    assists = g.falls + g.stalls
    g["hours"] = (g.time_min + g.back_min + assists * P["assist_min"]) / 60
    g["kwh"] = (g.energy_j + g.back_j) / 3.6e6 / P["drive_efficiency"]
    g["usd_time"] = g.hours * rate_h
    g["usd_energy"] = g.kwh * P["energy_usd_per_kwh"]
    g["usd_fall"] = g.falls * P["fall_usd"]
    g["usd_trip"] = g.usd_time + g.usd_energy + g.usd_fall
    g["usd_per_kg"] = g.usd_trip / g.payload_kg
    return g


def job_cost(g, cargo_kg):
    t = g.copy()
    t["trips"] = [math.ceil(cargo_kg / kg) for kg in t.payload_kg]
    t["usd_job"] = t.trips * t.usd_trip
    return t


if __name__ == "__main__":
    sweep, empty = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
    P = yaml.safe_load(open(sys.argv[3]))
    g = per_trip(sweep, empty, P)
    g.to_csv(sys.argv[4], index=False)
    cols = ["candidate", "payload_kg", "speed_mps", "runs", "clean_frac", "falls", "stalls", "time_min",
            "kwh", "usd_time", "usd_energy", "usd_fall", "usd_trip", "usd_per_kg"]
    print(g.sort_values("usd_per_kg")[cols].head(15).round(3).to_string(index=False))
    print("\nbest clean (every run 0 falls, 0 stalls) per payload:")
    c = g[g.clean_frac == 1].sort_values("usd_per_kg").groupby("payload_kg").head(1)
    print(c[cols].round(3).to_string(index=False))
