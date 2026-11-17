# PACE: Payload-Aware, Cost-Efficient Walking

A four-legged robot learns, in simulation, to carry a load over real rough ground efficiently,
plans routes that keep it on its feet, and prices every job in dollars.
CS 5130 (Applied Programming and Data Processing for AI), Northeastern University, Fall 2026.
Jagannath Kamat and Henry Mitrano.

## Pipeline

One package per stage, in the order of the master deck's sections
(full map: [docs/project/DECK_MAP.md](docs/project/DECK_MAP.md); plan: [docs/project/ROADMAP.md](docs/project/ROADMAP.md)).

```
BUILD             ADAPT            LEARN             OPTIMIZE   COST     SAFETY     TEST
terrain -> sim -> gait / train -> data -> models -> planner -> cost -> safety -> eval
USGS      MuJoCo   CPG + CMA-ES    Parquet  fall /    A* over    $ per    keep-outs, held-out
lidar,    Leaper   baseline; SAC   DuckDB,  energy /  (tile,     job,     load cap,  site, 95%
2 m tiles + load   load fine-tune  metrics  speed     heading)   best fit sim-only   intervals
```

| Package | Deck | What it does |
|---|---|---|
| `pace.terrain` | BUILD 16–23 | Real-site lidar to 2 m tiles with slope, roughness, step height; procedural terrain |
| `pace.sim` | BUILD 16–23 | ARC-RL Leaper in MuJoCo with payload; `walk()` returns one `WalkRecord` |
| `pace.gait` | ADAPT 28 | Stock trot check, then grid / random / CMA-ES tuning of the trot (baseline walker) |
| `pace.train` | ADAPT 24–31 | SAC base walker and the load fine-tune (90 % stop rule) |
| `pace.data` | LEARN 32, 13 | Walk table in Parquet, DuckDB views, semantic layer (`configs/metrics.yaml`) |
| `pace.models` | LEARN 33–40 | Fall probability, energy, speed; baseline vs boosted; calibration |
| `pace.planner` | OPTIMIZE 41–49 | A* and baselines (Dijkstra, weighted A*, shortest path, slope cut-off) |
| `pace.cost` | COST 50–57 | Dollar cost per step and per job; best-fit map |
| `pace.safety` | SAFETY 58–60 | Hard keep-outs, load limit, unknown terrain never priced, sim-only labels |
| `pace.eval` | TEST 61–66 | Held-out site evaluation against baselines, 95 % intervals |

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and git. Full guide: [docs/engineering/SETUP.md](docs/engineering/SETUP.md).

```bash
git clone --recurse-submodules <repo-url>
cd pace-walker
uv sync --all-extras        # Python 3.12 + every dependency, exact versions from uv.lock
uv run pace doctor          # checks packages, ARC-RL and steps the robot once
uv run pytest               # unit tests
uv run pace run configs/experiments/walk_log.yaml workers=4   # any experiment
```

## Play it

Drive the stock Leaper (ARC-RL's own trot, unchanged) live in a MuJoCo window:

```bash
uv run pace play                          # or: --preset fast --payload 0.2
uv run pace play --robot leaper_phys --terrain quincy   # real lidar ground (simulation)
uv run pace play --robot leaper_phys --job A --route least_cost --terrain-gait   # follow a route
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
(fields explained in [docs/engineering/DATA_DICTIONARY.md](docs/engineering/DATA_DICTIONARY.md)).

To see what a load does (simulation only): `uv run pace run configs/experiments/payload_check.yaml`,
`uv run pace run configs/experiments/terrain_walks.yaml workers=4`, then `uv run pace report load`.

To rebuild the real-terrain baseline table (Quincy job A, 54 runs, about 8 min, simulation only):
`uv run pace run configs/experiments/job_routes.yaml workers=4`, then `uv run pace report routes`.
`uv run pace report dataset` and `uv run pace report pipeline` draw the dataset summary and
the pipeline diagram into `reports/figures/`.

To fine-tune the Go1 walker on real terrain with payload (simulation only, about 10 min on
16 cores): `uv run pace run configs/experiments/go1_finetune.yaml`. The run folder holds the
learning curve, `summary.md` (before vs after on held-out patches) and `go1_finetuned.pt`,
usable as walker `go1_ppo:<that file>`.

To train the learned walker (simulation only): `uv run pace run configs/experiments/sac_train.yaml workers=3`
trains the base SAC walker (3 seeds × 1M steps, about an hour a seed on a laptop core), then
`uv run pace run configs/experiments/sac_finetune.yaml workers=3` teaches it to carry 10 → 20 → 40 %
load. Each run folder holds the learning curve (`curve.csv`) and `seed_<n>/checkpoint.pt`.

## Repo layout

```
src/pace/
  core/          shared types (WalkRecord, TileGrid, Route, ...), interfaces, math helpers
  terrain/ sim/ gait/ train/ data/ models/ planner/ cost/ safety/ eval/   one per deck section
  cli/           `pace` commands (tools, gait, sim)
  registry.py    name -> factory for robots, walkers, terrains, planners
  config.py      YAML configs -> validated dataclasses; experiments.py runs them
  runs.py        run folders with config + provenance; parallel.py for --workers
tests/           unit/ (no MuJoCo), sim/ (`-m sim`), contracts/ (slide-11 stubs, xfail)
configs/         metrics.yaml (semantic layer), sites, prices, experiments/*.yaml
data/            local only, not in git (see data/README.md)
runs/            one folder per run: config.yaml, manifest.json, outputs; not in git
reports/         progress report, final talk/report, figures for the deck's data slots
third_party/     ARC-RL robot code, pinned git submodule (MIT)
prototypes/      early experiments kept for reference
notebooks/       exploration only
docs/            ai/ (tracking, token rules), project/, engineering/, process/; index in docs/README.md
Dockerfile       headless Linux image for long runs (see docs/engineering/ARCHITECTURE.md)
```

## Credits

Robot model and environments: [ARC-RL](https://github.com/CarloRomeo427/ARC_RL) (MIT).
Terrain: USGS 3D Elevation Program 1 m lidar (public domain).
