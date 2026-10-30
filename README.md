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

## Play it

Drive the stock Leaper (ARC-RL's own trot, unchanged) live in a MuJoCo window:

```bash
uv run pace play                          # or: --preset fast --payload 0.2
```

On macOS this re-launches itself under `mjpython`, which MuJoCo's viewer needs there.
The camera follows the robot. Steering holds a target heading using the Oct 7 trick:
shorter hip strides on one side.

| Key | Does |
|---|---|
| ↑ / ↓ | faster / slower trot (slow, medium, fast) |
| ← / → | turn the target heading 30° left / right |
| Enter | go straight (target = current heading) |
| 6 | payload 0 → 20% → 40% of body mass |
| 7 | shove the torso sideways (2 m/s) |
| 8 | front-left leg loss on / off |
| 9 or Backspace | reset |
| Space | pause / resume |

A fall is counted, shown for 1 s, then the robot resets. The status panel (top left)
shows trot, payload, speed, heading, distance, falls and leg loss. Tab hides the viewer's
side panels. Letter keys toggle the viewer's visual flags, so the game avoids them.

To measure the gait instead of playing: `uv run pace gait-check --video --log-steps`
(fields explained in [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)).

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
