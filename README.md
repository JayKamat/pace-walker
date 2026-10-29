# PACE: Payload-Aware, Cost-Efficient Walking

A four-legged robot learns, in simulation, to carry a load over real rough ground efficiently,
plans routes that keep it on its feet, and prices every job in dollars.
CS 5130 (Applied Programming and Data Processing for AI), Northeastern University, Fall 2026.
Jagannath Kamat and Henry Mitrano.

## Pipeline

```
terrain  ->  sim  ->  gait  ->  data  ->  models  ->  planner  ->  cost  ->  eval
USGS lidar   MuJoCo   CPG      Parquet   fall /      A* over      $ per     held-out site,
2 m tiles    Leaper   tuning   DuckDB    energy /    (tile,       step and  baselines,
             + load            semantic  speed       heading)     per job   confidence
                               layer                                         intervals
```

| Package | What it does |
|---|---|
| `pace.terrain` | Real-site lidar to 2 m tiles with slope, roughness, step height; procedural terrain |
| `pace.sim` | ARC-RL Leaper in MuJoCo with payload; one logged walk per call |
| `pace.gait` | Gait search: grid, random, CMA-ES |
| `pace.data` | Walk logs in Parquet, DuckDB queries, semantic layer, splits by site |
| `pace.models` | Fall probability, energy, speed; baseline vs boosted; calibration |
| `pace.planner` | A* and baselines (Dijkstra, weighted A*, shortest path, slope cut-off) |
| `pace.cost` | Dollar cost per step and per job; best-fit map |
| `pace.eval` | End-to-end evaluation against baselines |

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and git. Full guide: [docs/SETUP.md](docs/SETUP.md).

```bash
git clone --recurse-submodules <repo-url>
cd pace-walker
uv sync --all-extras        # Python 3.12 + every dependency, exact versions from uv.lock
uv run pace doctor          # checks packages, ARC-RL and steps the robot once
uv run pytest               # unit tests
```

## Repo layout

```
src/pace/        the package (one folder per pipeline stage)
tests/           unit tests (pytest); `-m sim` marks tests that need MuJoCo
configs/         sites, prices and run settings (YAML)
data/            local only, not in git (see data/README.md)
third_party/     ARC-RL robot code, pinned git submodule (MIT)
prototypes/      early experiments kept for reference
notebooks/       exploration only
docs/            setup guide, team workflow
```

## Credits

Robot model and environments: [ARC-RL](https://github.com/CarloRomeo427/ARC_RL) (MIT).
Terrain: USGS 3D Elevation Program 1 m lidar (public domain).
