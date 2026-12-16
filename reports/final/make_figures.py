"""Draw the final report's results figure from the measured numbers in docs/project/STATUS.md.

Every number below is copied from STATUS.md, where each one is listed with the run folder and
command that produced it. Simulation only. Run from the repo root:

    uv run python reports/final/make_figures.py

Writes reports/final/img/results.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 6.5})

OUT = Path(__file__).parent / "img"
BASE, MID, PACE, WHATIF = "#9b9b96", "#6fa8dc", "#3f8f5a", "#e69138"

# (a) Walker: clean job A trips (no fall, no stall), least-cost route, 150 trips per load.
#     STATUS.md "Lidar-aware heavy carrier".
LOADS = ["90 kg", "100 kg", "110 kg"]
BLIND = [100.0, 94.0, 39.0]
LIDAR = [99.3, 99.3, 97.3]

# (b) Route choice at 60 kg, 30 walked trips per route.
#     STATUS.md "Power and energy per terrain type, and the route priced in dollars".
ROUTES = ["shortest\n360 m", "fastest\n385 m", "least kWh\n393 m", "least $\n406 m"]
ROUTE_FALLS = [9.9, 1.3, 0.0, 0.0]
ROUTE_COST = ["$19,800", "$2,612", "$6.88", "$6.99"]

# (c) Obstacles hit, 110 kg, first 122 m of job A, all densities. STATUS.md "Chaos events".
CHAOS = ["blind", "sense +\ntrack", "+ predict\n3 s ahead", "+ load-\npriced"]
CHAOS_HIT = [51.8, 19.2, 2.5, 1.6]

# (d) Ground: falls per 28 m crossing of a random ground field, 110 kg. STATUS.md "Ground chaos".
GROUND = ["straight\nline", "live\ncamera", "prior-scan\nroute", "+ cooler\nknees*"]
GROUND_FALLS = [3.05, 3.4, 1.10, 0.35]


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=7.6, loc="left", fontweight="bold", pad=4)
    ax.set_ylabel(ylabel, fontsize=6.6)
    ax.tick_params(labelsize=6.0, length=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", lw=0.4, color="#e3e3e0")
    ax.set_axisbelow(True)


def _labels(ax, bars, fmt: str, dy: float) -> None:
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", fontsize=6.0)


def results_figure(path: Path) -> Path:
    """Four panels: walker, route, obstacles, ground. Baseline grey, PACE green."""
    fig, axes = plt.subplots(1, 4, figsize=(7.3, 2.25), dpi=300)

    ax = axes[0]
    x = range(len(LOADS))
    b1 = ax.bar([i - 0.2 for i in x], BLIND, 0.38, color=BASE, label="blind walker")
    b2 = ax.bar([i + 0.2 for i in x], LIDAR, 0.38, color=PACE, label="lidar walker")
    _labels(ax, b1, "{:.0f}", 1.5)
    _labels(ax, b2, "{:.0f}", 1.5)
    ax.set_xticks(list(x), LOADS)
    ax.set_ylim(0, 128)
    ax.legend(fontsize=5.8, frameon=False, loc="upper center", ncol=2, handlelength=1)
    _style(ax, "(a) Walker: clean trips", "% of 150 job A trips")

    ax = axes[1]
    bars = ax.bar(ROUTES, ROUTE_FALLS, 0.6, color=[BASE, MID, PACE, PACE])
    for b, cost in zip(bars, ROUTE_COST, strict=True):
        x0, h = b.get_x() + b.get_width() / 2, b.get_height()
        ax.text(x0, h + 0.25, f"{h:.1f}\n{cost}", ha="center", fontsize=5.8)
    ax.set_ylim(0, 13.5)
    _style(ax, "(b) Route: falls, $ per trip", "falls per trip (60 kg)")

    ax = axes[2]
    bars = ax.bar(CHAOS, CHAOS_HIT, 0.6, color=[BASE, BASE, MID, PACE])
    _labels(ax, bars, "{:.1f}%", 1.0)
    ax.set_ylim(0, 60)
    _style(ax, "(c) Obstacles hit", "% of ~690 obstacles")

    ax = axes[3]
    bars = ax.bar(GROUND, GROUND_FALLS, 0.6, color=[BASE, BASE, PACE, WHATIF])
    bars[3].set_hatch("////")
    bars[3].set_edgecolor("white")
    _labels(ax, bars, "{:.2f}", 0.06)
    ax.set_ylim(0, 4.0)
    _style(ax, "(d) Mixed ground", "falls per 28 m crossing")

    for ax in axes:
        for t in ax.get_xticklabels():
            t.set_fontsize(5.7)
    fig.tight_layout(pad=0.4, w_pad=0.9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(results_figure(OUT / "results.png"))
