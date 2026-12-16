# data/

Local data for the pipeline. Simulation only. New files here stay local (the folders are in
`.gitignore`); for the final submission a curated snapshot is committed so the studies can be
re-run and checked without the team Drive.

| Folder | What | In git? | How to get or rebuild it |
|---|---|---|---|
| `raw/quincy/quincy_600m.npz` | 600 m window of the USGS 3DEP 1 m lidar DEM at Quincy Quarries, MA (public domain) | yes (1.4 MB) | fetched and cached automatically on first use (`pace.play.fetch_quincy_window`) |
| `external/` | MuJoCo Menagerie and MuJoCo Playground (Go1 model and policy) | no (900 MB) | fetched automatically at pinned commits on first use (`pace.sim.go1.fetch_go1_assets`) |
| `processed/walks/` | the walk table: `WalkRecord` rows, Parquet partitioned by site (`site=flat`, `site=synth`) | yes | `uv run pace walk-log`, `uv run pace walk-terrain` or `pace run configs/experiments/terrain_walks.yaml` |
| `interim/cost/` | energy, cost and route studies of the heavy carrier: scripts, the 21,600-walk dataset (`patch_energy/main_runs.csv`), the fitted effort model (`patch_energy/fit/effort_model.pkl`), candidate and priced routes, result tables | yes (no videos) | `scripts/` in that folder, run from the repo root (see below) |
| `interim/gold/` | Go1 and heavy-carrier evaluation scripts and result tables (payload limits, motor heat, side packs) | yes (no videos) | `interim/gold/scripts/` |
| `interim/quincy/` | the course robot on Quincy job A: patch sweep, routes, batch tables; [README](interim/quincy/README.md) | yes (no videos) | `interim/quincy/scripts/` |
| `interim/sac/` | SAC walker gait clips and training helpers (memory guard, monitor) | scripts only | `interim/sac/scripts/` |
| `interim/films/` | rendered films for the talk | no (videos) | `uv run pace film <demo>` |

Not committed: videos (`*.mp4`), the 106 MB per-sample energy log
(`interim/cost/patch_energy/main_samples.parquet`, rebuilt by `patch_energy.py`), large
diagnostic arrays and training logs.

## Re-running a study script

The study scripts are the exact code behind the numbers in
[docs/project/STATUS.md](../docs/project/STATUS.md). They read and write paths relative to the
repo root, so run them from there, for example:

```bash
# effort model: fit power, speed, fall and stall hazards from the 21,600 walks (about 1 min)
uv run python data/interim/cost/scripts/terrain_effort.py data/interim/cost/patch_energy/main data/interim/cost/patch_energy/fit
# price job A routes at 60 kg with that model and the estimate prices
uv run python data/interim/cost/scripts/route_cost.py data/interim/cost/patch_energy/fit/effort_model.pkl data/interim/cost/prices_estimate.yaml 60 data/interim/cost/patch_energy/route60
# walk the priced routes with the lidar walker: 30 trips each at 60 kg -> val60.csv
uv run python data/interim/cost/scripts/route_validate.py data/interim/cost/patch_energy/route60_routes.npz \
  shortest,fastest,least_energy,least_usd 60 30 data/interim/cost/patch_energy/val60.csv
```

Each script's docstring gives its exact arguments. The 21,600 walks themselves come from
`data/interim/cost/scripts/patch_energy.py` (about 14 min on 13 workers).
