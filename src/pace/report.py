"""Report figures made from the walk table (app layer; simulation only).

    uv run pace report load      # reports/figures/slide22_load_effect.png

Each figure reads ``data/processed/walks`` (written by ``pace walk-log`` / ``pace walk-terrain``
or their experiment YAMLs), so it can be rebuilt from a clean checkout.
"""

from __future__ import annotations

from pathlib import Path

from pace.paths import PROCESSED, REPO_ROOT

FIGURES = REPO_ROOT / "reports" / "figures"
LOAD_COLORS = {0.0: "#86b6ef", 0.2: "#2a78d6", 0.4: "#0d366b"}  # one hue, light to dark
PRESET_COLORS = {"medium": "#2a78d6", "fast": "#eb6834"}
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a66", "#e6e5e1", "#fcfcfb"
UPHILL = (0, 45, 315)


def read_walks(root: Path | None = None):
    """The whole walk table as a DataFrame, de-duplicated on ``walk_id`` (latest part wins)."""
    import pandas as pd

    root = Path(root) if root else PROCESSED / "walks"
    parts = sorted(root.glob("site=*/part-*.parquet"))
    if not parts:
        raise FileNotFoundError(
            f"no walk table under {root}; run `pace run configs/experiments/payload_check.yaml` "
            "and `pace run configs/experiments/terrain_walks.yaml` first"
        )
    frames = []
    for p in parts:
        df = pd.read_parquet(p)
        df["site"] = p.parent.name.removeprefix("site=")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("walk_id", keep="last")
    df["preset"] = df["gait"].str.extract(r'"preset": "(\w+)"')
    df["energy_per_m"] = df["energy_J"] / df["distance_m"].where(df["distance_m"] > 0.05)
    return df


def load_effect_tables(df) -> dict:
    """The numbers behind the load figure: flat floor by preset and load (scaled robot),
    and fall rate on made-up tiles by slope, heading and load."""
    flat = df[(df["site"] == "flat") & df["walk_id"].isin(_phys_ids(df))]
    synth = df[df["site"] == "synth"].copy()
    if flat.empty or synth.empty:
        raise ValueError("need leaper_phys walks on site=flat and walks on site=synth")
    synth["slope_deg"] = synth["tile_id"].str.extract(r"^s([\d.]+)_")[0].astype(float)
    synth["roughness_m"] = synth["tile_id"].str.extract(r"_r([\d.]+)_")[0].astype(float)
    return {
        "flat": flat.groupby(["preset", "load_frac"], as_index=False).agg(
            walks=("walk_id", "size"),
            falls=("fell", "sum"),
            speed_mps=("speed_mps", "mean"),
            energy_per_m=("energy_per_m", "mean"),
            cot=("cot", "mean"),
        ),
        "uphill": synth[synth["heading_deg"].isin(UPHILL)]
        .groupby(["slope_deg", "load_frac"], as_index=False)
        .agg(walks=("walk_id", "size"), fall_rate=("fell", "mean")),
        "heading": synth[synth["slope_deg"] == synth["slope_deg"].max()]
        .groupby(["heading_deg", "load_frac"], as_index=False)
        .agg(walks=("walk_id", "size"), fall_rate=("fell", "mean")),
        "roughness": synth.groupby(["roughness_m", "load_frac"], as_index=False).agg(
            walks=("walk_id", "size"), fall_rate=("fell", "mean"), speed_mps=("speed_mps", "mean")
        ),
        "max_slope": float(synth["slope_deg"].max()),
    }


def _phys_ids(df):
    """Flat-floor walks of the scaled robot: their CoT is O(1); the stock model's is O(100)."""
    flat = df[df["site"] == "flat"]
    return flat.loc[flat["cot"] < 50, "walk_id"]


def load_effect_figure(root: Path | None = None, out: Path | None = None) -> Path:
    """Four small panels: what a load does to speed, energy and falls (deck slide 22)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = load_effect_tables(read_walks(root))
    out = Path(out) if out else FIGURES / "slide22_load_effect.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": GRID,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.6), facecolor=SURFACE)
    (a, b), (c, d) = axes
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)

    flat = t["flat"][t["flat"]["preset"].isin(PRESET_COLORS)]
    for ax, col in ((a, "speed_mps"), (b, "energy_per_m")):
        ends = flat[flat["load_frac"] == flat["load_frac"].max()].set_index("preset")[col]
        close = ends.max() - ends.min() < 0.06 * ends.max()  # end labels would collide
        for preset, g in flat.groupby("preset", sort=False):
            x, y = g["load_frac"] * 100, g[col]
            dy = (8 if ends[preset] == ends.max() else -8) if close else 0
            ax.plot(
                x,
                y,
                color=PRESET_COLORS[preset],
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
            )
            change = 100 * (y.iloc[-1] / y.iloc[0] - 1)
            ax.annotate(
                f"{preset} trot  {change:+.0f} %",
                (x.iloc[-1], y.iloc[-1]),
                xytext=(6, dy),
                textcoords="offset points",
                va="center",
                color=INK,
            )
        ax.set_xticks([0, 20, 40])
        ax.set_xlim(-3, 62)
        ax.set_ylim(0, None)
        ax.set_xlabel("load (% of body mass)")
    a.set_title("Flat floor: speed (m/s)", loc="left", fontsize=10, color=INK)
    b.set_title("Flat floor: energy per meter (J/m)", loc="left", fontsize=10, color=INK)

    for ax, table, xcol in ((c, t["uphill"], "slope_deg"), (d, t["heading"], "heading_deg")):
        for load, g in table.groupby("load_frac"):
            ax.plot(
                g[xcol],
                100 * g["fall_rate"],
                color=LOAD_COLORS[load],
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
                label=f"{load * 100:.0f} % load",
            )
        ax.set_ylim(0, 100)
        ax.set_xticks(sorted(table[xcol].unique()))
    c.set_title("Walking uphill: falls (% of walks)", loc="left", fontsize=10, color=INK)
    c.set_xlabel("slope (degrees), headings within 45° of straight uphill")
    c.legend(frameon=False, loc="upper left")
    d.set_title(
        f"{t['max_slope']:g}° slope: falls by heading (% of walks)",
        loc="left",
        fontsize=10,
        color=INK,
    )
    d.set_xlabel("heading (0 = straight uphill, 180 = downhill)")
    fig.text(
        0.01,
        0.005,
        "Simulation only. Scaled Leaper (15 kg, 80 N·m motors), ARC-RL's "
        "hand-made trot, made-up terrain tiles. PRELIMINARY.",
        fontsize=7.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


# --- shared figure helpers --------------------------------------------------------------------
GAIT_COLORS = {"stock": "#9a9891", "balance": "#eb6834", "terrain_gait": "#2a78d6"}
GAIT_LABELS = {"stock": "stock trot", "balance": "balance reflex", "terrain_gait": "terrain-aware"}
STATUS_COLORS = {"works": "#2a78d6", "stand-in": "#eb6834", "stub": "#9a9891"}


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": GRID,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    return plt


def _clean(ax, grid: str | None = "y"):
    ax.set_facecolor(SURFACE)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


def _save(fig, out: Path, note: str, top: float = 1.0) -> Path:
    fig.text(0.01, 0.005, note, fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, top))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out


# --- slot 23: what the walk table holds -------------------------------------------------------
def dataset_tables(df) -> dict:
    """The numbers behind the dataset figure: walks and falls per site, and fall rate on the
    made-up tiles by slope x heading and by bump height x load."""
    synth = df[df["site"] == "synth"].copy()
    if synth.empty:
        raise ValueError("need walks on site=synth (run configs/experiments/terrain_walks.yaml)")
    synth["slope_deg"] = synth["tile_id"].str.extract(r"^s([\d.]+)_")[0].astype(float)
    synth["roughness_m"] = synth["tile_id"].str.extract(r"_r([\d.]+)_")[0].astype(float)
    return {
        "sites": df.groupby("site", as_index=False).agg(
            walks=("walk_id", "size"),
            falls=("fell", "sum"),
            tiles=("tile_id", "nunique"),
            hours=("t_end_s", lambda s: s.sum() / 3600),
            km=("distance_m", lambda s: s.sum() / 1000),
        ),
        "slope_heading": synth.pivot_table(
            index="slope_deg", columns="heading_deg", values="fell", aggfunc="mean"
        ),
        "roughness": synth.groupby(["roughness_m", "load_frac"], as_index=False).agg(
            walks=("walk_id", "size"), fall_rate=("fell", "mean")
        ),
        "speed": synth.loc[~synth["fell"], ["load_frac", "speed_mps"]],
        "columns": len(df.columns) - 2,  # without the two columns read_walks adds
    }


def dataset_figure(root: Path | None = None, out: Path | None = None) -> Path:
    """Four panels summarising the walk table after the first logging runs (deck slot 23)."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    plt = _style()
    t = dataset_tables(read_walks(root))
    out = Path(out) if out else FIGURES / "slot23_dataset.png"
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.6), facecolor=SURFACE)
    (a, b), (c, d) = axes

    _clean(a, "x")
    s = t["sites"].sort_values("walks")
    stayed = s["walks"] - s["falls"]
    a.barh(s["site"], stayed, color=LOAD_COLORS[0.2], height=0.5, label="stayed up")
    a.barh(s["site"], s["falls"], left=stayed, color=PRESET_COLORS["fast"], height=0.5,
           label="fell", edgecolor=SURFACE, linewidth=2)  # fmt: skip
    for y, r in enumerate(s.itertuples()):
        a.text(r.walks, y, f"  {r.walks:,} walks · {r.tiles} tile(s) · {r.hours:.1f} h · "
               f"{r.km:.1f} km", va="center", color=INK)  # fmt: skip
    a.set_xlim(0, s["walks"].max() * 2.1)
    a.set_yticks(range(len(s)), [f"site = {x}" for x in s["site"]])
    a.set_xlabel("walks")
    a.legend(frameon=False, loc="lower right", ncol=2)
    total = int(s["walks"].sum())
    a.set_title(f"Walk table: {total:,} walks, {t['columns']} columns each", loc="left",
                fontsize=10, color=INK)  # fmt: skip

    _clean(b, None)
    m = 100 * t["slope_heading"]
    cmap = LinearSegmentedColormap.from_list("falls", ["#eef4fc", "#2a78d6", "#0d366b"])
    b.imshow(m.to_numpy(), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(m.to_numpy()):
        b.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > 45 else INK)
    b.set_xticks(range(m.shape[1]), [f"{h:g}°" for h in m.columns])
    b.set_yticks(range(m.shape[0]), [f"{x:g}°" for x in m.index])
    b.set_xlabel("heading (0° = straight uphill, 180° = downhill)")
    b.set_ylabel("slope")
    b.spines[:].set_visible(False)
    b.set_title("Made-up tiles: falls (% of walks) by slope and heading", loc="left",
                fontsize=10, color=INK)  # fmt: skip

    _clean(c)
    r = t["roughness"]
    levels = sorted(r["roughness_m"].unique())
    loads = sorted(r["load_frac"].unique())
    w = 0.8 / len(loads)
    for k, load in enumerate(loads):
        g = r[r["load_frac"] == load].set_index("roughness_m").reindex(levels)
        x = np.arange(len(levels)) + (k - (len(loads) - 1) / 2) * w
        bars = c.bar(x, 100 * g["fall_rate"], w * 0.9, color=LOAD_COLORS.get(load, MUTED),
                     label=f"{100 * load:.0f} % load")  # fmt: skip
        c.bar_label(bars, fmt="%.0f", padding=2, color=INK, fontsize=8)
    c.set_xticks(range(len(levels)), [f"{1000 * x:g} mm" for x in levels])
    c.set_xlabel("bump height (RMS)")
    c.set_ylim(0, None)
    c.legend(frameon=False, loc="upper left")
    c.set_title("Made-up tiles: falls (% of walks) by bump height", loc="left", fontsize=10,
                color=INK)  # fmt: skip

    _clean(d)
    sp = t["speed"]
    bins = np.linspace(0, max(0.8, float(sp["speed_mps"].max())), 25)
    for load in loads:
        v = sp.loc[sp["load_frac"] == load, "speed_mps"]
        h, _ = np.histogram(v, bins)
        d.plot((bins[:-1] + bins[1:]) / 2, h, color=LOAD_COLORS.get(load, MUTED), linewidth=2,
               label=f"{100 * load:.0f} % load (median {v.median():.2f} m/s)")  # fmt: skip
    d.set_xlabel("speed (m/s), walks that stayed up")
    d.set_ylim(0, None)
    d.legend(frameon=False, loc="upper left")
    d.set_title("Made-up tiles: walks by speed", loc="left", fontsize=10, color=INK)
    return _save(fig, out, "Simulation only. Scaled Leaper (15 kg, 80 N·m motors), ARC-RL's "
                 "hand-made trot, flat floor and made-up terrain tiles. PRELIMINARY.")  # fmt: skip


# --- job routes: routes x gaits on a real site ------------------------------------------------
def latest_run(name: str, root: Path | None = None) -> Path:
    """The newest ``runs/*_<name>`` folder that finished (has results.csv)."""
    import os

    from pace.paths import RUNS

    root = Path(root) if root else Path(os.environ.get("PACE_RUNS", RUNS))
    runs = sorted(p for p in root.glob(f"*_{name}*") if (p / "results.csv").exists())
    if not runs:
        raise FileNotFoundError(
            f"no finished {name} run under {root}; run "
            f"`pace run configs/experiments/{name}.yaml` first"
        )
    return runs[-1]


def routes_figure(run: Path | None = None, out: Path | None = None) -> Path:
    """Time, falls, stalls and unaided share per route and gait, from a ``job_routes`` run."""
    import numpy as np
    import pandas as pd

    plt = _style()
    run = Path(run) if run else latest_run("job_routes")
    df = pd.read_csv(run / "results.csv")
    if df.empty:
        raise ValueError(f"{run / 'results.csv'} has no rows")
    job = str(df["job"].iloc[0])
    out = Path(out) if out else FIGURES / f"job{job}_routes.png"
    df["unaided_pct"] = 100 * df["unaided_frac"]
    routes = [r for r in ("least_cost", "shortest") if r in set(df["route"])]
    gaits = [g for g in GAIT_COLORS if g in set(df["gait"])]
    panels = (("time_min", "Time to goal (min)", "%.1f"), ("falls", "Falls per run", "%.1f"),
              ("stalls", "Stalls per run", "%.1f"),
              ("unaided_pct", "Route walked unaided (%)", "%.0f"))  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.9), facecolor=SURFACE)
    w = 0.8 / len(gaits)
    for ax, (col, title, fmt) in zip(axes, panels, strict=True):
        _clean(ax)
        for k, g in enumerate(gaits):
            sub = df[df["gait"] == g].groupby("route")[col]
            mean = sub.mean().reindex(routes)
            x = np.arange(len(routes)) + (k - (len(gaits) - 1) / 2) * w
            ax.bar(x, mean, w * 0.9, color=GAIT_COLORS[g], label=GAIT_LABELS[g])
            lo, hi = sub.min().reindex(routes), sub.max().reindex(routes)
            ax.vlines(x, lo, hi, color=INK, linewidth=1)
            for xi, top, m in zip(x, hi, mean, strict=True):
                ax.annotate(fmt % m, (xi, top), (0, 3), textcoords="offset points",
                            ha="center", fontsize=8, color=INK)  # fmt: skip
        lengths = df.groupby("route")["route_m"].mean().reindex(routes)
        ticks = [f"{r.replace('_', ' ')}\n{m:.0f} m" for r, m in lengths.items()]
        ax.set_xticks(range(len(routes)), ticks)
        ax.set_ylim(0, None)
        ax.margins(y=0.12)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper left", ncol=len(gaits),
               bbox_to_anchor=(0.02, 1.0))  # fmt: skip
    n = int(df.groupby(["route", "gait"]).size().iloc[0])
    return _save(fig, out, f"Simulation only, PRELIMINARY. Quincy job {job}, scaled Leaper, bars "
                 f"= mean of {n} runs (loads x seeds), lines = lowest to highest run. Stand-in "
                 "planner, ILLUSTRATIVE fall curve.", top=0.93)  # fmt: skip


# --- pipeline diagram -------------------------------------------------------------------------
# (stage, package, what it does, status today). Keep in step with docs/project/DECK_MAP.md.
PIPELINE = (
    ("Terrain", "pace.terrain", "USGS 1 m lidar\n→ 2 m tiles, features", "stand-in"),
    ("Simulator", "pace.sim", "MuJoCo walks of the\nLeaper with a payload", "works"),
    ("Gait", "pace.gait · train", "stock and terrain-aware\ntrot; SAC to come", "works"),
    ("Walk table", "pace.sim → data", "one Parquet row per walk;\nDuckDB store to come", "works"),
    ("Risk model", "pace.models", "P(fall) per tile,\nheading and load", "stub"),
    ("Planner", "pace.planner", "A* over (tile, heading):\nleast cost vs shortest", "stand-in"),
    ("Cost", "pace.cost", "dollars per job,\nrobot vs drone", "stub"),
    ("Evaluation", "pace.eval · safety", "held-out site,\n95 % intervals, guards", "stub"),
)
STATUS_NOTES = {
    "works": "works today, tested",
    "stand-in": "runs today on a marked stand-in",
    "stub": "interface and first test only",
}


def pipeline_figure(out: Path | None = None) -> Path:
    """The pipeline as one row of stages, each marked with what is built today."""
    from matplotlib.patches import FancyBboxPatch

    plt = _style()
    out = Path(out) if out else FIGURES / "pipeline.png"
    n = len(PIPELINE)
    fig, ax = plt.subplots(figsize=(13, 2.6), facecolor=SURFACE)
    ax.set_xlim(0, n)
    ax.set_ylim(0.12, 1)
    ax.axis("off")
    for i, (name, pkg, what, status) in enumerate(PIPELINE):
        x = i + 0.06
        ax.add_patch(FancyBboxPatch((x, 0.2), 0.88, 0.62, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="white", ec=GRID, lw=1.2))  # fmt: skip
        ax.add_patch(FancyBboxPatch((x, 0.2), 0.88, 0.05, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc=STATUS_COLORS[status], ec="none"))  # fmt: skip
        ax.text(x + 0.44, 0.73, name, ha="center", va="center", fontsize=10.5, fontweight="bold")
        ax.text(x + 0.44, 0.64, pkg, ha="center", va="center", fontsize=7.5, color=MUTED,
                family="monospace")  # fmt: skip
        ax.text(x + 0.44, 0.48, what, ha="center", va="center", fontsize=8, linespacing=1.4)
        ax.text(x + 0.44, 0.31, status, ha="center", va="center", fontsize=8, color=MUTED)
        if i < n - 1:
            ax.annotate("", (i + 1.05, 0.51), (i + 0.95, 0.51),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))  # fmt: skip
    for k, (status, note) in enumerate(STATUS_NOTES.items()):
        box = "round,pad=0,rounding_size=0.01"
        ax.add_patch(FancyBboxPatch((0.06 + 2.2 * k, 0.92), 0.16, 0.04, boxstyle=box,
                                    fc=STATUS_COLORS[status], ec="none"))  # fmt: skip
        ax.text(0.27 + 2.2 * k, 0.94, f"{status}: {note}", va="center", fontsize=8.5)
    return _save(fig, out, "Every stage passes typed records (pace.core) to the next; one command "
                 "(pace run <experiment>.yaml) writes a run folder with config, code version and "
                 "outputs. Simulation only.")  # fmt: skip
