import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pace.play import quincy_job, quincy_map
res = json.load(open("data/interim/quincy/06_batch_payload_seeds/jobA_batch.json"))
routes = []; pts = {}
for r, col in (("shortest", "#d64541"), ("least_cost", "#1f6feb")):
    tile, xy, info = quincy_job("A", r)
    org = info["en"][1] - xy[1]
    rr = [x for x in res if x["route"] == r]
    nf = np.mean([x["falls"] for x in rr]); ns = np.mean([x["stalls"] for x in rr])
    routes.append((f"{r.replace('_', '-')}: {info['length_m']:.0f} m, mean {nf:.0f} falls / {ns:.0f} stalls ({len(rr)} runs)", col, info["en"][:, 0], info["en"][:, 1]))
    pts[r] = np.array([[f["x"] + org[0], f["y"] + org[1]] for x in rr for f in x["fall_list"]])
_orig = plt.Figure.savefig
def savefig(self, *a, **k):
    ax = self.axes[0]
    for r, c in (("shortest", "#8e1b16"), ("least_cost", "#0b3d91")):
        ax.scatter(pts[r][:, 0], pts[r][:, 1], s=16, c=c, edgecolors="white", linewidths=0.5, zorder=5, label=f"falls on {r.replace('_', '-')} ({len(pts[r])})")
    ax.set_xlim(331890, 332300); ax.set_ylim(4678520, 4678700)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8, frameon=False)
    return _orig(self, *a, **k)
plt.Figure.savefig = savefig
e, n = routes[0][2], routes[0][3]
quincy_map("data/interim/quincy/06_batch_payload_seeds/jobA_falls_map.png", None, None,
           "Quincy job A: where the robot fell (payload 0/20/40%, 3 seeds; simulation only)",
           routes, [("start", e[0], n[0]), ("goal", e[-1], n[-1])])
