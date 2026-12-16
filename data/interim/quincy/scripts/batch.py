import json, sys
from joblib import Parallel, delayed
def run(route, payload, seed):
    from pace.play import PlaySession, quincy_job
    tile, xy, info = quincy_job("A", route)
    s = PlaySession("medium", payload, seed, robot="leaper_phys", terrain=tile, route=xy)
    k = 0; falls = []; stalls0 = 0
    while k < 120000 and not s.route.done:
        if s.step():
            falls.append(dict(t_s=round(k * s.dt, 1), at_m=round(float(s.route.s[s.route.i]), 1),
                              x=round(float(s.data.qpos[0]), 1), y=round(float(s.data.qpos[1]), 1)))
        k += 1
    return dict(route=route, payload=payload, seed=seed, reached=s.route.done, falls=s.falls,
                stalls=s.stalls, sim_min=round(k * s.dt / 60, 1), fall_list=falls)
jobs = [(r, p, sd) for r in ("least_cost", "shortest") for p in (0.0, 0.2, 0.4) for sd in (0, 1, 2)]
res = Parallel(n_jobs=6)(delayed(run)(*j) for j in jobs)
json.dump(res, open(sys.argv[1], "w"))
for r in res: print(r["route"], r["payload"], r["seed"], r["reached"], r["falls"], r["stalls"], r["sim_min"])
