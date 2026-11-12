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
