import time
from pathlib import Path

from pace.paths import PROCESSED
from pace.runs import finish_run, start_run
from pace.sim.arcrl import cpg_controller_class
from pace.sim.rollout import walk_grid, write_walks

LOADS = [0.0, 0.1, 0.2, 0.3, 0.4]
SEEDS = list(range(15, 23))
DUTIES = [0.50, 0.60, 0.70]
HIP_AMPS = [20, 30, 40]
FREQ_BY_ROBOT = {"leaper": [1.5], "leaper_phys": [1.5, 1.7]}
ROBOTS = list(FREQ_BY_ROBOT)
WORKERS = 4
STEPS = 1000
BASE = dict(knee_flex_deg=-60, ankle_lift_deg=80, front_push_deg=30)
PRESET_META = {}
PRESETS = {}
for robot, frequencies in FREQ_BY_ROBOT.items():
    for freq in frequencies:
        fcode = int(round(freq * 10))
        for duty in DUTIES:
            for amp in HIP_AMPS:
                name = f"screen_{robot}_f{fcode}_d{int(round(duty*100))}_a{amp}"
                PRESETS[name] = dict(freq=freq, duty=duty, hip_amp_deg=amp, **BASE)
                PRESET_META[name] = {"robot": robot, "frequency_hz": freq,
                                     "duty": duty, "hip_amp_deg": amp}

controller_cls = cpg_controller_class("leaper")
controller_cls.PRESETS = {**controller_cls.PRESETS, **PRESETS}


def main():
    config = {
        "stage": "gait shape screen on flat floor",
        "description": "Cadence fixed near stage-1 safe/fast range; screen stance duty and hip swing amplitude.",
        "robot_frequency_hz": FREQ_BY_ROBOT,
        "duty_fraction": DUTIES,
        "hip_swing_amplitude_deg": HIP_AMPS,
        "loads_fraction_of_unloaded_body_mass": LOADS,
        "seeds": SEEDS,
        "max_control_steps": STEPS,
        "workers": WORKERS,
        "terrain": "flat floor, no obstacles",
        "fixed_other_cpg_settings": BASE,
        "preset_definitions": PRESETS,
    }
    run = start_run("baseline_duty_stride_screen", config, seeds=SEEDS)
    start = time.perf_counter()
    records = []
    for robot, frequencies in FREQ_BY_ROBOT.items():
        for freq in frequencies:
            names = [name for name, meta in PRESET_META.items()
                     if meta["robot"] == robot and meta["frequency_hz"] == freq]
            records.extend(walk_grid(names, LOADS, SEEDS, STEPS, WORKERS, robot, "cpg"))
    elapsed = time.perf_counter() - start
    parts = write_walks(records, PROCESSED / "walks", part=run.name)

    import numpy as np
    import pandas as pd
    from scipy import stats
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame([r.__dict__ for r in records])
    df["preset_name"] = df["gait"].str.extract(r'"preset":\s*"([^\"]+)"')
    df["robot"] = df["preset_name"].map(lambda name: PRESET_META[name]["robot"])
    for key in ("frequency_hz", "duty", "hip_amp_deg"):
        df[key] = df["preset_name"].map(lambda name: PRESET_META[name][key])
    df["fell"] = df["fell"].astype(bool)
    df["energy_per_m"] = df["energy_J"] / df["distance_m"].where(df["distance_m"] > 0.05)
    df.to_csv(run / "records.csv", index=False)

    summary_rows = []
    group_cols = ["robot", "frequency_hz", "duty", "hip_amp_deg", "load_frac"]
    for group, g in df.groupby(group_cols, sort=False):
        robot, freq, duty, amp, load = group
        good = g[~g.fell]
        n = len(good)
        mean = float(good.speed_mps.mean()) if n else float("nan")
        half = float(stats.t.ppf(.975, n-1) * stats.sem(good.speed_mps)) if n > 1 else float("nan")
        summary_rows.append({"robot": robot, "frequency_hz": freq, "duty": duty,
            "hip_amp_deg": amp, "load_frac": load, "n_total": len(g), "n_upright": n,
            "fall_rate": float(g.fell.mean()), "upright_speed_mean_mps": mean,
            "ci_low_mps": mean-half, "ci_high_mps": mean+half,
            "upright_energy_per_m": float(good.energy_per_m.mean()) if n else float("nan")})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(run / "summary.csv", index=False)

    # Select the setting with best average upright speed across all loads, requiring zero falls
    # in every sampled load cell. This is a screening choice, to be checked on new terrain/seeds.
    robust = summary.groupby(["robot", "frequency_hz", "duty", "hip_amp_deg"], as_index=False).agg(
        avg_speed=("upright_speed_mean_mps", "mean"), max_fall_rate=("fall_rate", "max"),
        falls=("fall_rate", "sum"), min_n_upright=("n_upright", "min"),
        avg_energy_per_m=("upright_energy_per_m", "mean"))
    robust = robust[robust.max_fall_rate == 0]
    robust = robust.sort_values(["robot", "avg_speed"], ascending=[True, False])
    robust.to_csv(run / "zero_fall_settings.csv", index=False)
    print("Best settings with zero falls in every load cell (screening only):")
    print(robust.groupby("robot", sort=False).head(6).round(4).to_string(index=False))

    # Heatmap screen: row groups are robot/cadence, columns are mass levels; cells are
    # duty x hip amplitude. Each cell labels successful speed and attempted-walk fall rate.
    conditions = [("leaper", 1.5), ("leaper_phys", 1.5), ("leaper_phys", 1.7)]
    fig, axes = plt.subplots(3, 5, figsize=(15, 9), sharex=True, sharey=True)
    vmax = summary.upright_speed_mean_mps.max()
    image = None
    for i, (robot, freq) in enumerate(conditions):
        for j, load in enumerate(LOADS):
            ax = axes[i, j]
            sub = summary[(summary.robot == robot) & (summary.frequency_hz == freq) & (summary.load_frac == load)]
            grid = sub.pivot(index="duty", columns="hip_amp_deg", values="upright_speed_mean_mps").reindex(index=DUTIES, columns=HIP_AMPS)
            image = ax.imshow(grid.values, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
            for yi, duty in enumerate(DUTIES):
                for xi, amp in enumerate(HIP_AMPS):
                    r = sub[(sub.duty == duty) & (sub.hip_amp_deg == amp)].iloc[0]
                    if r.n_upright:
                        txt = f"{r.upright_speed_mean_mps:.2f}\n{r.fall_rate:.0%} fall"
                    else:
                        txt = f"fell\n{r.fall_rate:.0%}"
                    ax.text(xi, yi, txt, ha="center", va="center", fontsize=7,
                            color="white" if (not r.n_upright or r.upright_speed_mean_mps < vmax*.55) else "black")
            if i == 0:
                ax.set_title(f"{load:.0%} added mass")
            if j == 0:
                ax.set_ylabel(f"{robot}\n{freq:g} Hz\nduty")
            if i == 2:
                ax.set_xlabel("Hip amplitude (deg)")
            ax.set_xticks(range(len(HIP_AMPS)), [str(x) for x in HIP_AMPS])
            ax.set_yticks(range(len(DUTIES)), [f"{x:.1f}" for x in DUTIES])
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Mean speed among upright walks (m/s)", shrink=.78)
    fig.suptitle("SIMULATION ONLY — duty × stride-size screen on flat ground (8 seeds per cell)\nCell text: upright speed; fall rate", y=1.02)
    fig.tight_layout()
    plot = run / "duty_stride_screen.png"
    fig.savefig(plot, dpi=180, bbox_inches="tight")
    plt.close(fig)

    outputs = {f"walks_{i}": p for i, p in enumerate(parts)}
    outputs.update({"records": run / "records.csv", "summary": run / "summary.csv",
                    "zero_fall_settings": run / "zero_fall_settings.csv", "plot": plot})
    finish_run(run, outputs, walks=len(records), grid_seconds=round(elapsed, 2),
               falls=int(df.fell.sum()))
    print(f"\n{len(records)} walks in {elapsed/60:.1f} min; {int(df.fell.sum())} falls.")
    print(f"Run: {run}\nPlot: {plot}")


if __name__ == "__main__":
    main()
