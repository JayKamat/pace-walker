import json
import time

from pace.paths import PROCESSED
from pace.runs import finish_run, start_run
from pace.sim.arcrl import cpg_controller_class
from pace.sim.rollout import walk_grid, write_walks

FREQUENCIES = [0.8, 1.0, 1.2, 1.4, 1.5, 1.7, 1.9, 2.1, 2.3]
LOADS = [0.0, 0.1, 0.2, 0.3, 0.4]
SEEDS = list(range(15))
ROBOTS = ["leaper", "leaper_phys"]
WORKERS = 4
STEPS = 1000
BASE = dict(duty=0.60, hip_amp_deg=30, knee_flex_deg=-60,
            ankle_lift_deg=80, front_push_deg=30)
PRESETS = {f"cad_{int(round(f * 10)):02d}": dict(freq=f, **BASE) for f in FREQUENCIES}

# Preset definitions are installed at module import so macOS spawn workers inherit them.
controller_cls = cpg_controller_class("leaper")
controller_cls.PRESETS = {**controller_cls.PRESETS, **PRESETS}


def main():
    config = {
        "stage": "broad cadence x additional torso mass sweep",
        "robots": ROBOTS,
        "frequencies_hz": FREQUENCIES,
        "loads_fraction_of_unloaded_body_mass": LOADS,
        "seeds": SEEDS,
        "max_control_steps": STEPS,
        "workers": WORKERS,
        "terrain": "flat floor, no obstacles",
        "fixed_cpg_settings": BASE,
        "preset_name_to_frequency_hz": {k: v["freq"] for k, v in PRESETS.items()},
        "why_two_robots": "stock Leaper baseline and PhysScale (15 kg, 80 N m) payload-sensitive variant",
    }
    run = start_run("baseline_cadence_load_sweep", config, seeds=SEEDS)
    start = time.perf_counter()
    records = []
    for robot in ROBOTS:
        records.extend(walk_grid(list(PRESETS), LOADS, SEEDS, STEPS, WORKERS, robot, "cpg"))
    elapsed = time.perf_counter() - start
    parts = write_walks(records, PROCESSED / "walks", part=run.name)

    # Import analysis packages only in the parent process, after all spawn workers finish.
    import numpy as np
    import pandas as pd
    from scipy import stats
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame([r.__dict__ for r in records])
    df["preset_name"] = df["gait"].str.extract(r'"preset":\s*"([^\"]+)"')
    freq_map = {name: values["freq"] for name, values in PRESETS.items()}
    df["frequency_hz"] = df["preset_name"].map(freq_map)
    df["energy_per_m"] = df["energy_J"] / df["distance_m"].where(df["distance_m"] > 0.05)
    df.to_csv(run / "records.csv", index=False)

    summary_rows = []
    for (robot, name, load), g in df.groupby(["robot", "preset_name", "load_frac"], sort=False):
        n = len(g)
        speed = g["speed_mps"].to_numpy()
        half = stats.t.ppf(0.975, n - 1) * stats.sem(speed)
        summary_rows.append({"robot": robot, "preset_name": name,
            "frequency_hz": freq_map[name], "load_frac": load, "n": n,
            "speed_mean_mps": float(np.mean(speed)), "speed_sd_mps": float(np.std(speed, ddof=1)),
            "ci_low_mps": float(np.mean(speed) - half), "ci_high_mps": float(np.mean(speed) + half),
            "fall_rate": float(g["fell"].mean()), "mean_distance_m": float(g["distance_m"].mean()),
            "mean_energy_per_m": float(g["energy_per_m"].mean())})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(run / "summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    colors = {0.0: "#333333", 0.1: "#75a9dc", 0.2: "#2369a8", 0.3: "#e48627", 0.4: "#a63d40"}
    for ax, robot in zip(axes, ROBOTS):
        for load in LOADS:
            g = summary[(summary.robot == robot) & (summary.load_frac == load)].sort_values("frequency_hz")
            ax.errorbar(g.frequency_hz, g.speed_mean_mps,
                yerr=[g.speed_mean_mps - g.ci_low_mps, g.ci_high_mps - g.speed_mean_mps],
                marker="o", markersize=4, capsize=2, linewidth=1.6,
                color=colors[load], label=f"{load:.0%} added mass")
        ax.axvline(1.5, color="#888888", linestyle="--", linewidth=1)
        ax.set_title("Stock Leaper" if robot == "leaper" else "PhysScale Leaper (15 kg, 80 N m)")
        ax.set_xlabel("CPG cadence (Hz); other gait settings fixed")
        ax.set_ylabel("Mean forward speed (m/s)")
        ax.grid(True, alpha=0.25)
        ax.legend(title="Added torso mass", fontsize=8)
    fig.suptitle("SIMULATION ONLY — cadence × added torso mass on flat ground (15 matched seeds)")
    fig.tight_layout()
    plot = run / "cadence_load_speed_by_robot.png"
    fig.savefig(plot, dpi=170)
    plt.close(fig)

    heat, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, robot in zip(axs, ROBOTS):
        sub = summary[summary.robot == robot]
        grid = sub.pivot(index="load_frac", columns="frequency_hz", values="speed_mean_mps")
        im = ax.imshow(grid.values, aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(len(grid.columns)), [f"{x:g}" for x in grid.columns])
        ax.set_yticks(range(len(grid.index)), [f"{x:.0%}" for x in grid.index])
        ax.set_xlabel("Cadence (Hz)")
        ax.set_ylabel("Added torso mass")
        ax.set_title("Stock Leaper" if robot == "leaper" else "PhysScale Leaper")
        heat.colorbar(im, ax=ax, label="Mean speed (m/s)")
    heat.suptitle("SIMULATION ONLY — speed map: cadence and added torso mass")
    heat.tight_layout()
    heatmap = run / "cadence_load_speed_heatmap.png"
    heat.savefig(heatmap, dpi=170)
    plt.close(heat)

    outputs = {f"walks_{i}": p for i, p in enumerate(parts)}
    outputs.update({"records": run / "records.csv", "summary": run / "summary.csv",
                    "speed_plot": plot, "speed_heatmap": heatmap})
    finish_run(run, outputs, walks=len(records), grid_seconds=round(elapsed, 2),
               all_fell=int(df.fell.sum()))
    print(summary.round(4).to_string(index=False))
    print(f"\n{len(records)} walks in {elapsed/60:.1f} min; falls: {int(df.fell.sum())}.")
    print(f"Run: {run}\nPlot: {plot}\nHeatmap: {heatmap}")


if __name__ == "__main__":
    main()
