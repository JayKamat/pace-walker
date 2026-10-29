import numpy as np, json, plan_preview as pp
a, s, z = pp.load(440, 840, 220, 620)
p = pp.risk_from_slope(s); r = -np.log1p(-p)
res = {}
for thr in [15, 20, 25]:
    rb = np.where(s > thr, 1e9, 0.0)       # blocked cells; otherwise distance only
    out = pp.astar(rb, (180, 10), (15, 190), 1.0)
    risk = sum(r[y, x] for y, x in out['path'][1:])
    blocked_on_path = sum(s[y, x] > thr for y, x in out['path'][1:])
    print(f"thr {thr}: len {out['length_m']:.0f} m, P(fall) {1-np.exp(-risk):.3f}, expanded {out['expanded']}, {out['ms']:.0f} ms, blocked cells crossed {blocked_on_path}")
    res[thr] = {'length_m': out['length_m'], 'p_fall': float(1-np.exp(-risk)), 'expanded': out['expanded'], 'ms': out['ms'], 'path': [list(map(int,q)) for q in out['path']]}
json.dump(res, open('prev_thresh.json', 'w'))
print('blocked frac', {t: float((s > t).mean().round(3)) for t in [15, 20, 25]})
