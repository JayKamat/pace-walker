"""Real-time-lidar stand-in (PROTOTYPE): re-plan a global route on the fine lidar heightmap.

The global route comes from the 2 m grid. A robot with live lidar sees the ground at the tile's
0.25 m resolution; this re-plans on a 0.5 m grid inside a band around the global route with
edge cost = length + lam * (-ln(1 - p_slope)) (+ mu per m of climb), so it steps around short
steep spots (e.g. the 20-28 deg drop beside job A's goal) the 2 m grid averages away.
uv run python local_refine.py <candidates.npz> <route_name> <out.npz> [band_m] [lam] [cell_m]"""
import math
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from pace.play import illustrative_risk, quincy_job
from pace.sim.go1 import start_x


def refine(tile, xy, band_m=6.0, lam=100.0, cell_m=0.5, mu=0.0):
    x0 = start_x(tile, "west"); h = tile.half_m
    xs = np.arange(-h - x0 + cell_m, h - x0 - cell_m, cell_m)  # robot frame
    ys = np.arange(-h + cell_m, h - cell_m, cell_m)
    X, Y = np.meshgrid(xs, ys)
    Z = tile.height_at(X + x0, Y)
    gy, gx = np.gradient(Z, cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    risk = -np.log1p(-illustrative_risk(slope))
    dense = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / (cell_m / 2))), endpoint=False)
                            for a, b in zip(xy[:-1], xy[1:])] + [xy[-1:]])
    near = np.zeros(Z.shape, bool)
    ci = np.clip(((dense[:, 0] - xs[0]) / cell_m).round().astype(int), 0, len(xs) - 1)
    ri = np.clip(((dense[:, 1] - ys[0]) / cell_m).round().astype(int), 0, len(ys) - 1)
    near[ri, ci] = True
    band = distance_transform_edt(~near) * cell_m <= band_m
    band &= X >= 0  # the simulated tile starts at the robot
    H, W = Z.shape
    idx = -np.ones(Z.shape, int); idx[band] = np.arange(band.sum())
    rows, cols, wts = [], [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            a = (slice(max(0, -dy), H - max(0, dy)), slice(max(0, -dx), W - max(0, dx)))
            b = (slice(max(0, dy), H - max(0, -dy)), slice(max(0, dx), W - max(0, -dx)))
            ok = band[a] & band[b]
            dz = Z[b][ok] - Z[a][ok]
            rows.append(idx[a][ok]); cols.append(idx[b][ok])
            wts.append(cell_m * math.hypot(dy, dx) + lam * risk[b][ok] * cell_m / 2 + mu * np.maximum(dz, 0))
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(band.sum(),) * 2).tocsr()
    rc = lambda p: (int(round((p[1] - ys[0]) / cell_m)), int(round((p[0] - xs[0]) / cell_m)))  # noqa: E731
    s, g = idx[rc(xy[0])], idx[rc(xy[-1])]
    _, pred = dijkstra(G, indices=s, return_predecessors=True)
    path = [g]
    while pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    inv = np.argwhere(band)
    cells = inv[path[::-1]]
    out = np.column_stack([xs[cells[:, 1]], ys[cells[:, 0]]])
    out = out[::2] if len(out) > 4 else out  # every 1 m is plenty for pure pursuit
    out[0], out[-1] = xy[0], xy[-1]
    along = slope[cells[:, 0], cells[:, 1]]
    return out, along


def route_slopes(tile, xy, cell_m=0.5):
    """Max and 95th-percentile ground slope (deg, 0.5 m) under a route."""
    x0 = start_x(tile, "west")
    d = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.25)), endpoint=False) for a, b in zip(xy[:-1], xy[1:])])
    zx = (tile.height_at(d[:, 0] + x0 + cell_m, d[:, 1]) - tile.height_at(d[:, 0] + x0 - cell_m, d[:, 1])) / (2 * cell_m)
    zy = (tile.height_at(d[:, 0] + x0, d[:, 1] + cell_m) - tile.height_at(d[:, 0] + x0, d[:, 1] - cell_m)) / (2 * cell_m)
    s = np.degrees(np.arctan(np.hypot(zx, zy)))
    return float(s.max()), float(np.percentile(s, 95)), float((s > 20).mean() * 100)


if __name__ == "__main__":
    cand, name, out = sys.argv[1:4]
    band = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
    lam = float(sys.argv[5]) if len(sys.argv) > 5 else 100.0
    cell = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
    tile, _, _ = quincy_job("A", "least_cost")
    xy = np.load(cand)[f"xy_{name}"]
    new, _ = refine(tile, xy, band, lam, cell)
    L = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())  # noqa: E731
    print(f"global  {L(xy):6.1f} m  slope max/p95/%>20deg {route_slopes(tile, xy)}")
    print(f"refined {L(new):6.1f} m  slope max/p95/%>20deg {route_slopes(tile, new)}")
    np.savez(out, names=[f"{name}_lidar"], **{f"xy_{name}_lidar": new})
