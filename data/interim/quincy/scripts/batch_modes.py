"""Job A x 2 routes x payload 0/20/40% x 3 seeds, for stock / balance / terrain-aware gait (simulation only).
usage: uv run python data/interim/quincy/scripts/batch_modes.py <out.json>"""
import csv, json, sys
from joblib import Parallel, delayed
def run(route, payload, seed, mode):
    from pace.play import PlaySession, quincy_job
    tile, xy, info = quincy_job("A", route)
    s = PlaySession("medium", payload, seed, robot="leaper_phys", terrain=tile, route=xy,
                    balance=mode == "balance", terrain_gait=mode == "terrain_gait")
    k = 0
    while k < 120000 and not s.route.done:
        s.step(); k += 1
    L = s.route.length_m
    return dict(route=route, payload=payload, seed=seed, mode=mode, reached=bool(s.route.done), falls=s.falls,
                stalls=s.stalls, sim_min=round(k * s.dt / 60, 1), assisted_m=round(s.assisted_m, 1),
                unassisted_frac=round(1 - s.assisted_m / L, 3))
jobs = [(r, p, sd, m) for m in ("stock", "balance", "terrain_gait") for r in ("least_cost", "shortest") for p in (0.0, 0.2, 0.4) for sd in (0, 1, 2)]
res = Parallel(n_jobs=8)(delayed(run)(*j) for j in jobs)
json.dump(res, open(sys.argv[1], "w"), indent=1)
with open(sys.argv[1].replace(".json", ".csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
