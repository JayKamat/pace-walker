"""Feasibility preview: distance-only vs risk-aware A* on a real USGS 3DEP 1 m lidar DEM (Quincy Quarries, MA).
Risk here is an illustrative slope->risk curve shaped after our 5-seed pilot, NOT the learned model."""
import numpy as np, heapq, time, json, sys

def load(r0, r1, c0, c1, cell=2):
    a = np.load('quincy2.npy')[r0:r1, c0:c1].astype(np.float64)
    H, W = a.shape[0] // cell, a.shape[1] // cell
    z = a[:H*cell, :W*cell].reshape(H, cell, W, cell).mean(axis=(1, 3))     # 2 m cells
    gy, gx = np.gradient(z, float(cell))
    s = np.degrees(np.arctan(np.hypot(gx, gy)))                             # slope at cell scale
    return a, s, z

def risk_from_slope(s, p0=1e-4, s50=30.0):
    beta = -np.log(p0 / (1 - p0)) / s50          # p(0)=p0, p(s50)=0.5
    p = 1 / (1 + np.exp(-(np.log(p0 / (1 - p0)) + beta * s)))
    return np.clip(p, 1e-6, 1 - 1e-9)

def astar(r, start, goal, lam, cell=2.0):
    H, W = r.shape
    moves = [(-1,0,1.0),(1,0,1.0),(0,-1,1.0),(0,1,1.0),(-1,-1,2**.5),(-1,1,2**.5),(1,-1,2**.5),(1,1,2**.5)]
    def h(n):
        dy, dx = abs(n[0]-goal[0]), abs(n[1]-goal[1])
        return cell * (max(dy, dx) + (2**.5 - 1) * min(dy, dx))     # octile: admissible because risk term >= 0
    g = {start: 0.0}; parent = {start: None}; closed = set()
    pq = [(h(start), 0.0, start)]; expanded = 0
    t0 = time.perf_counter()
    while pq:
        f, gc, n = heapq.heappop(pq)
        if n in closed: continue
        closed.add(n); expanded += 1
        if n == goal: break
        for dy, dx, m in moves:
            y, x = n[0]+dy, n[1]+dx
            if not (0 <= y < H and 0 <= x < W) or (y, x) in closed: continue
            ng = gc + cell*m + lam * r[y, x]
            if ng < g.get((y, x), 1e18):
                g[(y, x)] = ng; parent[(y, x)] = n
                heapq.heappush(pq, (ng + h((y, x)), ng, (y, x)))
    dt = time.perf_counter() - t0
    path = []; n = goal
    while n is not None: path.append(n); n = parent[n]
    path = path[::-1]
    length = sum(cell * (2**.5 if (a[0]!=b[0] and a[1]!=b[1]) else 1) for a, b in zip(path, path[1:]))
    risk = sum(r[y, x] for y, x in path[1:])
    return dict(path=path, length_m=length, p_fall=1-np.exp(-risk), expanded=expanded, ms=dt*1000)

if __name__ == '__main__':
    r0, r1, c0, c1 = map(int, sys.argv[1:5]); sy, sx, gy_, gx_ = map(int, sys.argv[5:9])
    a, s, z = load(r0, r1, c0, c1)
    p = risk_from_slope(s); r = -np.log1p(-p)
    print('grid', s.shape, 'slope cell pct', np.percentile(s, [25, 50, 75, 90]).round(1))
    out = {}
    for lam in [0, 10, 30, 100, 300, 1000]:
        res = astar(r, (sy, sx), (gy_, gx_), lam)
        out[lam] = res
        print(f"lam={lam:5}: len={res['length_m']:.0f} m  P(fall)={res['p_fall']:.3f}  expanded={res['expanded']}  {res['ms']:.0f} ms")
    np.save('prev_s.npy', s); np.save('prev_p.npy', p); np.save('prev_dem.npy', a)
    json.dump({str(k): {**v, 'path': [list(map(int, q)) for q in v['path']]} for k, v in out.items()}, open('prev_routes.json', 'w'))
