# Baseline gait, torso mass, and terrain experiments

**Status: verified simulation runs; not physical robot measurements.** These scripts explore
how gait cadence, stance timing, hip swing, additional torso mass, and simple terrain relate to
net forward speed and falls. They do not change the package's default gait or robot settings.

The scripts write timestamped records and plots to ignored `runs/` and `data/processed/`
folders. The checked-in YAML files preserve the settings used in the completed runs. The small
figures in `reports/experiments/baseline_gait_payload/figures/` are labeled simulation-only.

## Contents

| Script | Sweep |
|---|---|
| `run_cadence_load_sweep.py` | 9 cadences × 5 torso-mass levels × 15 seeds, on the ordinary flat floor, for both robot models. |
| `run_gait_shape_screen.py` | 3 stance fractions × 3 hip-swing amplitudes × 5 mass levels × 8 seeds; stock at 1.5 Hz and PhysScale at 1.5 and 1.7 Hz. |
| `run_easy_terrain_screen.py` | 4 gait settings on smooth or gently bumpy level ground and a 2° uphill heightfield; 6 seeds per setting. Screening only. |
| `run_easy_terrain_confirmation.py` | Same 1.5 Hz gait shape for both robot models; 4 easy heightfield surfaces × 5 mass levels × 15 fresh seeds. |
| `plot_gait_shape_screen.py` | Rebuilds the gait screen plot from a completed run's `records.csv`. |
| `prepare_figures.py` | Copies selected run plots to `reports/` and adds a simulation-only label. |

The terrain surfaces are synthetic: level or 2° uphill, with either no bumps or smooth random
bumps of 5 mm RMS height. The confirmation uses the same generated terrain tile for paired
settings. The ordinary flat-floor sweep and a flat heightfield are separate simulator paths.
In the confirmation, the stock robot fell frequently on the flat heightfield even though it did
not fall on the ordinary flat floor in the cadence sweep. Treat stock-robot heightfield results
as a simulator limitation to investigate, not as a physical claim about flat ground.

“Additional torso mass” means a box attached to the torso, expressed as a fraction of the
unloaded robot's body mass. The models are not the same mass: stock Leaper is about 0.22 kg;
PhysScale is 15 kg. A 40% addition is therefore about 0.088 kg versus 6 kg. Compare trends
within each model; do not interpret equal percentages as equal kilogram loads.

## Re-run

From the repository root, after `uv sync --all-extras`:

```bash
uv run python experiments/baseline_gait_payload/run_cadence_load_sweep.py
uv run python experiments/baseline_gait_payload/run_gait_shape_screen.py
uv run python experiments/baseline_gait_payload/run_easy_terrain_screen.py
uv run python experiments/baseline_gait_payload/run_easy_terrain_confirmation.py
```

Each command prints its new `runs/<timestamp>_<name>` directory. To rebuild the gait screen
plot for one such run:

```bash
uv run python experiments/baseline_gait_payload/plot_gait_shape_screen.py runs/<gait-screen-run>
```

To refresh the checked-in figures, pass the run folders that contain the source plots:

```bash
uv run python experiments/baseline_gait_payload/prepare_figures.py \
  runs/<cadence-run> runs/<gait-screen-run> runs/<terrain-confirmation-run>
```

Exact settings from the completed runs are in `configs/`. Raw CSV and Parquet records are
intentionally not checked in; each run folder records them locally for analysis.
