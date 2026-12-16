"""Per-slope-band gait search (CMA-ES) for leaper_phys on made-up slopes. Simulation only."""
import json, sys, math, numpy as np, cma
from joblib import Parallel, delayed
D = math.pi / 180
NAMES = ["freq", "duty", "hip", "knee", "ankle", "push", "kp", "kd", "lean", "bal"]
LO = np.array([0.8, 0.50, 10, -80, 30, 0, 0.4, 0.05, -0.4, 0.0])
HI = np.array([2.2, 0.80, 40, -25, 100, 45, 3.0, 0.50, 0.6, 1.0])
STOCK = dict(freq=1.2, duty=0.6, hip=30, knee=-55, ankle=75, push=25, kp=0.8, kd=0.15, lean=0.0, bal=0.0)
PEN = 2.0
def to_params(u):
    v = LO + np.clip(u, 0, 1) * (HI - LO); return dict(zip(NAMES, v.tolist()))
def to_u(p): return (np.array([p[n] for n in NAMES]) - LO) / (HI - LO)
def trial(p, slope, payload, seed, steps=600):
    from pace.play import PlaySession
    from pace.sim.heightfield import synth_tile
    aspect = 0.0 if slope >= 0 else 180.0
    t = synth_tile(slope_deg=abs(slope), aspect_deg=aspect, size_m=16.0, seed=seed, roughness_m=0.03)
    s = PlaySession("medium", payload, seed, robot="leaper_phys", terrain=t, balance=p["bal"] > 0.5)
    c = s.ctrl
    c.freq, c.duty = p["freq"], p["duty"]; c.phase_dt = 2 * math.pi * c.freq * c.dt
    c.hip_amp, c.knee_flex, c.ankle_mag, c.front_push = p["hip"] * D, p["knee"] * D, p["ankle"] * D, p["push"] * D
    c.kp, c.kd = p["kp"], p["kd"]
    od = type(c).desired_qpos
    def desired(self, phase=None):
        q = od(self, phase).copy(); q[[1, 4]] -= max(p["lean"], 0); q[[7, 10]] += min(p["lean"], 0); return q
    c.desired_qpos = desired.__get__(c)
    prog, seg = 0.0, 0.0
    for _ in range(steps):
        if s.step(): prog += seg; seg = 0.0
        else: seg = max(seg, float(s.data.qpos[0]))
    prog += seg; falls = s.falls; s.close()
    return prog, falls
def score(p, slopes, payloads=(0.0, 0.4), seeds=(0, 1)):
    r = [trial(p, sl, pl, sd) for sl in slopes for pl in payloads for sd in seeds]
    prog = np.mean([a for a, _ in r]); falls = np.mean([b for _, b in r])
    return prog - PEN * falls, prog, falls
if __name__ == "__main__":
    band = sys.argv[1]; slopes = [float(v) for v in sys.argv[2].split(",")]; out = sys.argv[3]; gens = int(sys.argv[4])
    PEN = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0; globals()["PEN"] = PEN
    init = json.load(open(sys.argv[6]))["best"] if len(sys.argv) > 6 else STOCK
    stock = score(STOCK, slopes)
    es = cma.CMAEvolutionStrategy(to_u(init).tolist(), 0.15, {"bounds": [0, 1], "popsize": 16, "seed": 1, "verbose": -9})
    i0 = score(init, slopes); best = (i0[0], init, i0)
    for g in range(gens):
        X = es.ask(); P = [to_params(x) for x in X]
        R = Parallel(n_jobs=8)(delayed(score)(p, slopes) for p in P)
        es.tell(X, [-r[0] for r in R])
        i = int(np.argmax([r[0] for r in R]))
        if R[i][0] > best[0]: best = (R[i][0], P[i], R[i])
        print(band, "gen", g, "best obj %.2f prog %.2f falls %.2f" % (best[2][0], best[2][1], best[2][2]), flush=True)
    # re-check best on fresh seeds
    check = score(best[1], slopes, seeds=(5, 6, 7)); stock_check = score(STOCK, slopes, seeds=(5, 6, 7))
    json.dump(dict(band=band, slopes=slopes, stock=stock, stock_check=stock_check, best=best[1], best_score=best[2], check=check), open(out, "w"), indent=1)
    print(band, "STOCK prog %.2f falls %.2f | BEST prog %.2f falls %.2f (fresh seeds)" % (stock_check[1], stock_check[2], check[1], check[2]))
    print({k: round(v, 2) for k, v in best[1].items()})
