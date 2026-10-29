import json, numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap
from style import *
plt.rcParams['font.family'] = 'Inter'
dem = np.load('prev_dem.npy'); p = np.load('prev_p.npy'); routes = json.load(open('prev_routes.json'))
show = [('0', 'Shortest path', ORANGE), ('1000', 'Risk-aware (λ = 1000)', BLUE)]
hs = LightSource(315, 45).hillshade(dem, vert_exag=2)
fig = plt.figure(figsize=(3.4, 3.22))
ax = fig.add_axes([0.01, 0.145, 0.80, 0.845])
ext = [0, dem.shape[1], dem.shape[0], 0]
ax.imshow(hs, cmap='gray', extent=ext, vmin=0.1, vmax=1.0)
cm = LinearSegmentedColormap.from_list('r', ['#ffffff00', '#f4b183cc', '#d6402bdd'])
im = ax.imshow(np.clip(np.log10(p), -4, 0), cmap=cm, extent=ext, vmin=-4, vmax=0, interpolation='nearest')
for lam, name, col in show:
    r = routes[lam]; pts = np.array(r['path']) * 2 + 1
    ax.plot(pts[:, 1], pts[:, 0], color=col, lw=2.0, solid_capstyle='round',
            label=f"{name}: {r['length_m']:.0f} m, P(fall) {r["p_fall"]:.3f}")
s = np.array(routes['0']['path'][0]) * 2 + 1; g = np.array(routes['0']['path'][-1]) * 2 + 1
ax.plot(s[1], s[0], 'o', color=INK, ms=5); ax.plot(g[1], g[0], '*', color=INK, ms=9)
ax.text(s[1]+10, s[0]+4, 'start', color=INK, fontsize=7, weight='bold')
ax.text(g[1]-10, g[0]+18, 'goal', color=INK, fontsize=7, weight='bold', ha='right')
ax.plot([280, 380], [385, 385], color=INK, lw=2.5); ax.text(330, 377, '100 m', color=INK, ha='center', fontsize=7, weight='bold')
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_color(GRID)
cax = fig.add_axes([0.83, 0.33, 0.03, 0.56])
cb = fig.colorbar(im, cax=cax); cb.set_ticks([-4, -2, 0]); cb.set_ticklabels(['10⁻⁴', '10⁻²', '1'])
cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_visible(False)
cb.set_label('fall chance per 2 m cell', fontsize=6.5, labelpad=2)
fig.legend(loc='lower left', ncol=1, fontsize=7, frameon=False, bbox_to_anchor=(0.0, 0.0), handlelength=1.6)
plt.savefig(sys.argv[1], dpi=300)
