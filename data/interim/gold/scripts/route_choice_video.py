"""Explainer video: how PACE picks job A's route (stand-in planner, ILLUSTRATIVE risk curve).
uv run python route_choice_video.py <out.mp4>"""
import math
import sys

import imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from pace.config import load_yaml
from pace.play import ROUTE_CELL_M, fetch_quincy_window, illustrative_risk

out = sys.argv[1]
job = load_yaml("sites")["sites"]["quincy"]["jobs"]["A"]
d = np.load(fetch_quincy_window())
z, w0, n0 = d["z"].astype(float), float(d["west_m"]), float(d["north_m"])
c = int(ROUTE_CELL_M)
h, w = z.shape[0] // c, z.shape[1] // c
zc = z[: h * c, : w * c].reshape(h, c, w, c).mean(axis=(1, 3))
gy, gx = np.gradient(zc, ROUTE_CELL_M)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
p = illustrative_risk(slope)
risk = -np.log1p(-p)  # -ln(1 - p): adds up along a route to -ln P(no fall)
to_rc = lambda e, n: (int((n0 - n) // ROUTE_CELL_M), int((e - w0) // ROUTE_CELL_M))  # noqa: E731
S, G = to_rc(*job["start"]), to_rc(*job["goal"])
idx = np.arange(h * w).reshape(h, w)


def graph(lam):
    rows, cols, wts = [], [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            a = idx[max(0, -dy): h - max(0, dy), max(0, -dx): w - max(0, dx)]
            b = idx[max(0, dy): h - max(0, -dy), max(0, dx): w - max(0, -dx)]
            rows.append(a.ravel()); cols.append(b.ravel())
            wts.append(ROUTE_CELL_M * math.hypot(dy, dx) + lam * risk.flat[b.ravel()])
    return coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(h * w, h * w)).tocsr()


def plan(lam):
    dist, pred = dijkstra(graph(lam), indices=idx[S], return_predecessors=True)
    path = [idx[G]]
    while pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    rc = np.array(np.unravel_index(path[::-1], (h, w))).T
    length = float(np.sum(ROUTE_CELL_M * np.hypot(*np.diff(rc, axis=0).T)))
    pf = 1 - math.exp(-float(risk.flat[path[:-1]].sum()))
    return rc, length, pf, dist.reshape(h, w)


short = plan(1e-3)
lc = plan(100.0)
sweep = {lam: plan(lam) for lam in (0.0, 3.0, 10.0, 30.0, 100.0, 300.0)}
hs = LightSource(315, 45).hillshade(zc, vert_exag=2)
r0, r1 = max(0, min(S[0], G[0]) - 70), min(h, max(S[0], G[0]) + 70)
c0, c1 = max(0, S[1] - 15), min(w, G[1] + 15)
crop = (slice(r0, r1), slice(c0, c1))
FIG = (12.8, 7.2)
frames = []


def canvas(title, sub):
    fig = plt.figure(figsize=FIG, dpi=100)
    fig.text(0.02, 0.95, title, fontsize=20, weight="bold")
    fig.text(0.02, 0.905, sub, fontsize=12.5, color="#333")
    fig.text(0.98, 0.015, "Quincy Quarries, USGS 3DEP 1 m lidar · simulation only · stand-in planner, ILLUSTRATIVE risk curve",
             fontsize=9, color="#666", ha="right")
    return fig


def grab(fig, n=1):
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    frames.extend([img] * n)


def base_ax(fig, rect=(0.03, 0.06, 0.6, 0.8)):
    ax = fig.add_axes(rect)
    ax.imshow(hs[crop], cmap="gray", extent=(c0, c1, r1, r0))
    ax.set_xticks([]); ax.set_yticks([])
    return ax


def endpoints(ax):
    ax.plot(S[1], S[0], "o", ms=12, color="#2ca02c", mec="white", mew=2)
    ax.plot(G[1], G[0], "*", ms=20, color="#ffbf00", mec="black", mew=1)
    ax.text(S[1] - 2, S[0] - 6, "start", fontsize=12, color="white", weight="bold")
    ax.text(G[1] - 8, G[0] - 6, "goal", fontsize=12, color="white", weight="bold")


def side(fig, lines, y=0.82):
    for t in lines:
        fig.text(0.68, y, t, fontsize=13, va="top", wrap=True)
        y -= 0.055 * (1 + t.count("\n"))


# 1. the job
fig = canvas("How PACE picks a route: job A", "Deliver a load across Quincy quarry: start (green) to goal (star), 360 m apart in a straight line.")
ax = base_ax(fig); endpoints(ax)
side(fig, ["The map is real ground:\nUSGS lidar, 1 m height grid.", "Dark streaks are the quarry walls:\nsteep rock faces.",
           "Question: which way should a\nloaded robot walk?"])
grab(fig, 75)

# 2. slope
fig = canvas("Step 1: slope of every 2 m cell", "Steepness from the height grid (degrees). Half the ground is under 7 degrees; the walls (about 5 % of cells) are over 30, up to 74.")
ax = base_ax(fig); im = ax.imshow(slope[crop], cmap="magma", vmin=0, vmax=45, alpha=0.75, extent=(c0, c1, r1, r0)); endpoints(ax)
fig.colorbar(im, ax=ax, fraction=0.03, label="slope (deg)")
side(fig, ["Every cell gets a slope from\nits neighbours' heights.", "Steep cells are where walkers\nfall (patch sweep: falls track\nthe 90th-percentile slope)."])
grab(fig, 75)

# 3. risk
fig = canvas("Step 2: fall chance per cell", "Stand-in curve: p(fall) = 0.0001 on flat ground, 0.5 at 30 degrees (ILLUSTRATIVE, to be replaced by Henry's learned fall model).")
ax = base_ax(fig, (0.03, 0.06, 0.6, 0.8)); im = ax.imshow(p[crop], cmap="Reds", vmin=0, vmax=0.6, alpha=0.8, extent=(c0, c1, r1, r0)); endpoints(ax)
ax2 = fig.add_axes((0.69, 0.42, 0.28, 0.38)); s_ = np.linspace(0, 50, 200)
ax2.plot(s_, illustrative_risk(s_), color="#c0392b", lw=2.5); ax2.set_xlabel("slope (deg)"); ax2.set_ylabel("p(fall) in a cell"); ax2.grid(alpha=0.3)
fig.text(0.66, 0.33, "Chance of finishing a route without\na fall multiplies cell by cell:\nP(no fall) = (1-p1)(1-p2)...\nso risk adds up as -ln(1-p).", fontsize=13, va="top")
grab(fig, 90)

# 4. cost
fig = canvas("Step 3: one cost per step", "Each step's cost = its length + lambda x its risk. lambda turns risk into metres (here 100 m per unit of -ln(1-p)).")
ax = base_ax(fig); cost_map = ROUTE_CELL_M + 100.0 * risk
im = ax.imshow(np.log10(cost_map[crop]), cmap="viridis", alpha=0.8, extent=(c0, c1, r1, r0)); endpoints(ax)
fig.colorbar(im, ax=ax, fraction=0.03, label="log10 cost of entering a cell")
side(fig, ["cost = length + lambda x (-ln(1-p))", "lambda = 0: only distance counts\n(shortest route).",
           "lambda = 100: one wall cell costs\nas much as a long detour.", "In PACE's full version the cost is in\ndollars: energy + time + C_fall x risk."])
grab(fig, 90)

# 5. search wavefront
for name, (rc, length, pf, dist), col in (("shortest", short, "#d64541"), ("least-cost", lc, "#1f6feb")):
    dmax = dist[G]
    for q in np.linspace(0.02, 1.0, 40):
        fig = canvas(f"Step 4: search ({'lambda = 0, distance only' if name == 'shortest' else 'lambda = 100, distance + risk'})",
                     "Dijkstra's algorithm grows outward from the start in order of total cost until it reaches the goal.")
        ax = base_ax(fig); reach = np.where(dist <= q * dmax, dist, np.nan)
        ax.imshow(reach[crop], cmap="Blues" if name != "shortest" else "Reds", alpha=0.55, extent=(c0, c1, r1, r0)); endpoints(ax)
        if q >= 1.0:
            ax.plot(rc[:, 1], rc[:, 0], color=col, lw=3.5)
        side(fig, [f"Shaded: cells reached at cost\nbelow {q * dmax:,.0f}.", "The first time the goal is reached,\nthe trail back is the cheapest route."])
        grab(fig, 2 if q < 1.0 else 50)

# 6. both routes
fig = canvas("Result: two routes", "Shortest goes straight over the quarry wall; least-cost bends around it for 9 % more distance.")
ax = base_ax(fig); endpoints(ax)
ax.plot(short[0][:, 1], short[0][:, 0], color="#d64541", lw=3.5, label="shortest")
ax.plot(lc[0][:, 1], lc[0][:, 0], color="#1f6feb", lw=3.5, label="least-cost")
ax.legend(loc="lower left", fontsize=12)
side(fig, [f"Shortest: {short[1]:.0f} m, planned P(fall) {short[2]:.2f}", f"Least-cost: {lc[1]:.0f} m, planned P(fall) {lc[2]:.2f}",
           "Walked by the fine-tuned Go1\n(3 loads x 3 seeds, PRELIMINARY):",
           "  shortest: 9.8 min, 12.7 falls", "  least-cost: 7.9 min, 0 falls",
           "Longer on paper, faster in practice:\nno time lost to falls and stalls."])
grab(fig, 125)

# 7. lambda sweep
fig = canvas("How much is a fall worth? (lambda)", "Raising lambda trades distance for safety; PACE will set it from prices (cost of a fall in dollars).")
ax = base_ax(fig, (0.03, 0.06, 0.55, 0.8)); endpoints(ax)
cols = plt.cm.cool(np.linspace(0, 1, len(sweep)))
for (lam, (rc, length, pf, _)), cc in zip(sweep.items(), cols):
    ax.plot(rc[:, 1], rc[:, 0], color=cc, lw=2.5, label=f"lambda {lam:g}")
ax.legend(loc="lower left", fontsize=10)
ax3 = fig.add_axes((0.66, 0.2, 0.3, 0.5))
L = [v[1] for v in sweep.values()]; P = [v[2] for v in sweep.values()]
ax3.plot(L, P, "o-", color="#555"); [ax3.annotate(f"{k:g}", (l_, p_), textcoords="offset points", xytext=(5, 5)) for k, l_, p_ in zip(sweep, L, P)]
ax3.set_xlabel("route length (m)"); ax3.set_ylabel("planned P(fall)"); ax3.grid(alpha=0.3)
grab(fig, 125)

# 8. what's next
fig = canvas("What changes next", "Today's planner is a stand-in so the robots have something to walk.")
side(fig, ["1. Risk from data, not a curve: Henry's fall model trained on logged walks\n    (now real-robot Go1 walks), per tile, heading and load.",
           "2. A* over (tile, 8 headings) instead of Dijkstra on cells: the robot's\n    heading changes its risk (uphill vs across a slope).",
           "3. Cost in dollars: energy + time + C_fall x (-ln P(no fall)),\n    with sourced prices, compared against a drone for the same job.",
           "4. Held-out site: plan and walk a site never used in training."], y=0.8)
fig.texts[-1]  # keep
grab(fig, 125)

imageio.mimsave(out, frames, fps=25, macro_block_size=8)
print(out, len(frames), "frames", f"shortest {short[1]:.0f} m p {short[2]:.2f}; least-cost {lc[1]:.0f} m p {lc[2]:.2f}",
      {k: (round(v[1]), round(v[2], 2)) for k, v in sweep.items()})
