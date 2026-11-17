# Architecture

How the code is organised so each stage can be built, tested and swapped on its own, and so
runs scale from a laptop to a cloud machine. The science plan is the master deck
([DECK_MAP.md](../project/DECK_MAP.md)); this page is the engineering side. What each stage
does in plain words, and why, is in [CONCEPTS.md](../project/CONCEPTS.md); every stage module
opens with a matching `Concept:` paragraph.

## Layers and the dependency rule

```
                  app layer: cli/, experiments.py, play.py, doctor.py
                  (wires everything together; may import anything)
                                        |
   section packages (one per deck section; each depends only on what is below or left of it)
   terrain   sim ──► gait, train         data   models   planner   cost   safety      eval
   (BUILD)  (BUILD)   (ADAPT)            (LEARN)          (OPTIMIZE) (COST) (SAFETY)  (TEST,
      │       │          │                  │      │         │        │      │     uses all)
      └───────┴──────────┴────────┬─────────┴──────┴─────────┴────────┴──────┘
                                  ▼
   infrastructure: core/ (types, protocols, geometry) · registry · config · runs · parallel · paths
```

- **`pace.core`** holds what stages exchange: `WalkRecord`, `TileGrid`, `Route`,
  `CostBreakdown`, `EvalReport` (`core/types.py`), the interfaces `Walker`, `Planner`,
  `RiskModel`, `CostModel` (`core/protocols.py`), and pure math helpers. It imports nothing
  else from `pace`.
- **Section packages talk through core types, not through each other.** `planner` never imports
  `sim`, and `models` never imports `planner`. `gait` and `train` may use `sim`, since they run
  walks. `eval` sits at the end and may use everything.
- **Enforced by a test:** `tests/unit/test_layering.py` scans every import and fails on a
  forbidden one. If you add a package, add its rule there.

## Plugging in new variants: the registry

`pace.registry` maps names to factories, so a new robot, walker, terrain or planner is one
decorated function. Nothing that uses it needs editing:

```python
from pace.registry import WALKERS


@WALKERS.register("sac")
def _sac(env, setting="base"):  # setting = checkpoint name
    from pace.train.policy import SacWalker

    return SacWalker(env, checkpoint=setting)
```

After that, `pace walk-log --walker sac --presets base` and `walker: sac` in an experiment
YAML both work. Built-ins today: robots `leaper` (stock) and `leaper_phys` (15 kg, 80 N·m motors), walker `cpg`, terrain `flat`, no planners.
`pace.play` (app layer) also holds two marked stand-ins until the real modules land: a direct
read of the Quincy lidar tile (for `pace.terrain`) and `grid_routes` (for `pace.planner`).
Factories import lazily, so importing the registry never loads MuJoCo. A walker implements
`reset()`, `act()`, `advance()` and `settings()` (see `pace.core.protocols.Walker`).

## One episode loop

`pace.sim.episode.run_episode(env, walker, seed, max_steps, before_step, after_step)` is the
only place an episode is stepped. The gait check, the walk log and, later, SAC evaluation all
use it, so falls, distance and energy are computed one way. Per-step logging
(`sim/steplog.py`) and video frames plug in through the two callbacks.

## Configs and runs

- `configs/*.yaml` hold shared settings: `metrics.yaml` (the semantic layer), `sites.yaml`,
  `prices.yaml`. Read them with `pace.config.load_yaml("metrics")`.
- `configs/experiments/*.yaml` describe runs. `pace run <file> [key=value ...]` validates the
  file into a dataclass (`pace.config.EXPERIMENTS`) and runs it. Unknown keys and out-of-range
  values are errors. In zsh, quote list overrides: `'loads=[0, 0.2]'`.
- **Every run writes `runs/<timestamp>_<name>/`** with `config.yaml` (exact settings) and
  `manifest.json` (git commit and dirty flag, package versions, Python, platform, seeds,
  outputs, timing). A number in a report can always be traced back to the code and settings
  that made it.
- To add an experiment: a config dataclass in `config.py`, a runner in `experiments.py`, an
  entry in both `EXPERIMENTS` and `RUNNERS`, a YAML in `configs/experiments/`, and optionally
  a CLI command in `cli/`.

## Data layout

| What | Where | In git? |
|---|---|---|
| Walk table | `data/processed/walks/site=<site>/part-<run_id>.parquet` | no |
| Run records, CSVs, videos, step logs | `runs/<timestamp>_<name>/` | no |
| Lidar, heightfields | `data/raw/`, `data/interim/` | no |
| Deck figures | `reports/figures/slotNN_<name>.png` | yes (small PNGs) |

The walk table only grows: each run adds part files and never rewrites old ones. Read it with
DuckDB, `SELECT * FROM read_parquet('data/processed/walks/*/*.parquet', hive_partitioning =
true)`. Re-running the same settings adds rows with the same `walk_id`, so de-duplicate on
`walk_id` when reading (that's `pace.data.query`'s job). Override folders with `PACE_DATA`,
`PACE_RUNS`, `PACE_CONFIGS`, and the robot code with `ARC_RL_PATH`.

## Scaling

- **More cores:** `--workers N` (or `workers: N` in YAML) spreads independent episodes over N
  processes. Results are identical to `--workers 1` (tested). On Jay's Mac (6 performance
  cores), 45 walks drop from 8.7 s to 2.8 s with 4 workers. Bigger batches gain more, because
  process start-up is a fixed cost.
- **Bigger machines:** the `Dockerfile` builds a headless Linux image for long runs (SAC
  training, thousands of walks). Mount `runs/` and `data/` as volumes.
- **More robots, walkers, planners:** register them (see above). No core changes needed.

## Deploying

- **Version:** only in `pyproject.toml`; `pace.__version__` reads it. Record changes in
  `CHANGELOG.md`.
- **Package:** `uv build` makes a wheel and sdist. The wheel bundles `configs/` as
  `pace/_configs`, so an installed `pace` finds its metric definitions without the repo.
  The robot code (ARC-RL) is a submodule, not in the wheel: point `ARC_RL_PATH` at a checkout.
- **Release:** bump the version, add a CHANGELOG entry, merge to `main`, then push a tag
  `v<version>`. `.github/workflows/release.yml` builds and attaches the wheel and sdist to a
  GitHub Release.
- **CI:** Ubuntu on every push or PR to `main`/`dev` (lint, unit tests, build, then sim tests
  and `pace doctor`). The full suite on macOS runs on demand: Actions → "CI (macOS, manual)"
  → Run workflow.

## Tests

| Folder | What | Marker |
|---|---|---|
| `tests/unit/` | fast, no MuJoCo: layering, registry, configs, runs, geometry, terrain features | none |
| `tests/sim/` | needs MuJoCo + ARC-RL: env, gait check, walk log, play session, parallel = serial | `sim` |
| `tests/contracts/` | slide-11 first tests for each stub, `xfail` until implemented | none |

`uv run pytest -m "not sim"` runs in under a second. Sim tests skip themselves when MuJoCo or
the submodule is missing.
