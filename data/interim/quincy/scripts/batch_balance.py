"""Job A x 2 routes x payload 0/20/40% x 3 seeds, balance reflex off vs on (simulation only).
usage: uv run python data/interim/quincy/scripts/batch_balance.py <out.json>"""
import csv, json, sys
from joblib import Parallel, delayed
def run(route, payload, seed, balance):
    from pace.play import PlaySession, quincy_job
    tile, xy, info = quincy_job("A", route)
    s = PlaySession("medium", payload, seed, robot="leaper_phys", terrain=tile, route=xy, balance=balance)
    k = 0
    while k < 120000 and not s.route.done:
        s.step(); k += 1
    return dict(route=route, payload=payload, seed=seed, balance=balance, reached=bool(s.route.done),
                falls=s.falls, stalls=s.stalls, sim_min=round(k * s.dt / 60, 1))
jobs = [(r, p, sd, b) for b in (False, True) for r in ("least_cost", "shortest") for p in (0.0, 0.2, 0.4) for sd in (0, 1, 2)]
res = Parallel(n_jobs=8)(delayed(run)(*j) for j in jobs)
json.dump(res, open(sys.argv[1], "w"), indent=1)
with open(sys.argv[1].replace(".json", ".csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
