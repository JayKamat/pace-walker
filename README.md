# PACE: Payload-Aware, Cost-Efficient Walking over Real Terrain

<p align="center">
  <a href="https://github.com/JayKamat/pace-walker/releases/download/final-submission/PACE_film_1_six_stages.mp4"><img src="docs/media/six_stages.gif" width="100%" alt="Six stages, one job: from the 0.22 kg course robot to the 85.5 kg heavy carrier with lidar, obstacles and 13 ground types (simulation)"></a>
  <br><sub>Six stages, one job (simulation). Click to download the full film.</sub>
</p>

**How and where should a legged robot walk with a load, so each job costs the least?**
PACE takes real lidar terrain, a start, a goal and a payload, and returns a route priced in
dollars, with the walker that carries the load along it. A four-legged robot learns to walk
with a load in simulation, a route planner keeps it on its feet, and every route gets one
price:

```
cost ($) = time + energy + C_fall × (−ln P(no fall))
```

CS 5130 Applied Programming and Data Processing for AI, Northeastern University, final project
(Theme 4: Reasoning, Search and Decision Systems). Jagannath Kamat and Henry Mitrano.

> **Simulation only.** Every result comes from MuJoCo simulation; the 85.5 kg heavy carrier is a
> hypothetical robot. Numbers are labelled like the talk (VERIFIED, PRELIMINARY, ESTIMATE, ...)
> and each one is listed with the run that produced it in
> [docs/project/STATUS.md](docs/project/STATUS.md).

| Deliverable | File |
|---|---|
| Final report (4 pages) | [reports/final/final_report.pdf](reports/final/final_report.pdf) |
| Final talk (7 slides) | [reports/final/PACE_Final_Talk.pdf](reports/final/PACE_Final_Talk.pdf); PowerPoint and Keynote copies with speaker notes in the [release](https://github.com/JayKamat/pace-walker/releases/tag/final-submission) |
| Films (6 × 1 min, HD) | [release: final-submission](https://github.com/JayKamat/pace-walker/releases/tag/final-submission) |
| Progress report | [reports/progress_report/progress_report.pdf](reports/progress_report/progress_report.pdf) |

## See it walk

Simulation only. Each clip is a few seconds of a film from the talk; click it to download the full HD film (1 min, mp4).

<table>
<tr>
<td width="50%"><a href="https://github.com/JayKamat/pace-walker/releases/download/final-submission/PACE_film_4_heavy_carrier_lidar_110kg.mp4"><img src="docs/media/carrier_110kg.gif" alt="Heavy carrier with 110 kg on job A, lidar walker"></a><br><sub><b>110 kg on real lidar terrain.</b> The lidar walker's 35-point height scan (top right) and its 12 joint targets, with the balance radar.</sub></td>
<td width="50%"><a href="https://github.com/JayKamat/pace-walker/releases/download/final-submission/PACE_film_2_obstacles_110kg.mp4"><img src="docs/media/obstacles.gif" alt="Obstacles sensed, tracked, predicted and avoided at 110 kg"></a><br><sub><b>Obstacles.</b> Rocks, crates and moving people are tracked, predicted 3 s ahead and passed with a gap that grows with the load.</sub></td>
</tr>
<tr>
<td width="50%"><a href="https://github.com/JayKamat/pace-walker/releases/download/final-submission/PACE_film_3_mixed_ground_jobA.mp4"><img src="docs/media/mixed_ground.gif" alt="Job A across 13 ground types on a prior-scan route"></a><br><sub><b>13 ground types.</b> The robot feels slip and sinkage, and the route keeps out of ice, mud and loose rock.</sub></td>
<td width="50%"><a href="https://github.com/JayKamat/pace-walker/releases/download/final-submission/PACE_film_6_trip_map_122m.mp4"><img src="docs/media/trip_map.gif" alt="A 122 m trip with 16 obstacles on the lidar map"></a><br><sub><b>One trip, 122 m, 16 obstacles:</b> 0 hits and 0 falls, on the lidar slope map.</sub></td>
</tr>
</table>

![Six stages, one job: course robot, Go1, heavy carrier, lidar walker, obstacles, 13 grounds](reports/final/img/stages.jpg)

## What it does

**Input:** a site's lidar elevation map (USGS 3DEP, 1 m), a start and a goal, a payload in kg.
**Output:** a route as a list of `(x, y)` points in meters, with its expected time, battery
energy, falls and dollar cost per trip; while walking, the walker's 12 joint targets every 20 ms.

*Example, job A at Quincy Quarries, MA, 60 kg:* the shortest route (360 m) made the walker fall
9.9 times per trip, an expected $19,800 a trip. PACE's least-cost route (406 m) was walked 30
times with no fall, 0.24 kWh and $6.99 a trip.

## Results (simulation only, PRELIMINARY)

| Question | Baseline | PACE | Reproduce |
|---|---|---|---|
| Walker on job A at 110 kg, clean trips (150 per load) | blind walker 39 % | lidar walker **97.3 %** | [STATUS: lidar-aware carrier](docs/project/STATUS.md#lidar-aware-heavy-carrier-hypothetical-robot-preliminary-simulation-only) |
| Route at 60 kg, falls and $ per trip (30 trips per route) | shortest 9.9, $19,800 | least-$ **0, $6.99** | `data/interim/cost/scripts/route_cost.py`, `route_validate.py` |
| Energy model on unseen patches (R²) | — | power **0.947**, speed 0.906 | `data/interim/cost/scripts/terrain_effort.py` (about 1 min) |
| Obstacles hit at 110 kg (≈690 obstacles) | blind 51.8 % | **1.6 %** | `uv run pace chaos --seeds 10 --workers 4` |
| Falls over 25 ground cases at 110 kg | as trained 48 % | slip reflex 32 %, estimate-driven **27 %** | `uv run pace ground --adapt runs/ground_models/ground_adapt_module.pt` |
| Falls per 28 m crossing of mixed ground | straight 3.05 | prior-scan route **1.10** | `uv run pace ground-nav trials --classifier runs/ground_models/ground_camera_classifier_v2.pt --adapt runs/ground_models/ground_adapt_module.pt` |
| Balance stress falls (840 walks) | 369 | balance retrain **301** | `uv run pace stress --seeds 30 --workers 4` |
| Go1 on held-out patches, 40 % load, falls | pretrained 70 % | fine-tuned **19 ± 5 %** | `uv run pace run configs/experiments/go1_finetune.yaml` |

![Baseline vs PACE](reports/final/img/results.png)

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and git; uv installs Python 3.12 for this repo only.
Tested on macOS (Apple Silicon) and Linux x86-64; Windows uses the same commands in PowerShell
([Windows step by step](docs/engineering/RUNNING.md#windows-step-by-step)).
Full guide: [docs/engineering/SETUP.md](docs/engineering/SETUP.md). Commands for every OS,
robot, demo and helper script: [docs/engineering/RUNNING.md](docs/engineering/RUNNING.md).

**One command** checks a clone end to end (setup, tests, every robot's job A run without a
window, the effort model and the route prices, about 6 min):

```bash
./scripts/reproduce.sh                                            # macOS / Linux
powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1    # Windows
```

Or step by step:

```bash
git clone --recurse-submodules https://github.com/JayKamat/pace-walker.git
cd pace-walker
uv sync --all-extras          # Python 3.12 + exact package versions from uv.lock
uv run pace doctor            # checks packages, the robot code and steps the robot once: "All good."
uv run pytest                 # 176 tests (unit, simulator, contracts), about 15 s
uv run pace demo --check      # every demo's walkers and routes are present
```

The trained walkers ship with the repo ([runs/README.md](runs/README.md)), so nothing needs
retraining. External robot models (MuJoCo Menagerie, MuJoCo Playground) and the Quincy lidar
window are downloaded automatically, at pinned versions, the first time they are needed.
The `lineup` demo also shows three more Menagerie robots (ANYmal C, Spot, Go2); fetch them once
after the first demo or test run has downloaded Menagerie:

```bash
git -C data/external/mujoco_menagerie sparse-checkout add anybotics_anymal_c boston_dynamics_spot unitree_go2
```

### Pick a robot simulation to watch

`uv run pace demo` (or double-click `demos/PACE demo menu.command` on macOS,
`demos\PACE demo menu.bat` on Windows) opens a menu of every robot simulation we achieved, from
the course robot to the 110 kg heavy carrier. Type a number: the run plays live in a MuJoCo
window (Space pause, Up/Down speed, R replay, N new seed, C camera, B balance markers, L lidar
scan, Esc back to the menu). Add `--headless` after a demo's name to print its results instead:

![The pace demo menu in a terminal, and a headless run's results](docs/media/demo_menu.png)

All demo names, robots and launchers: [docs/engineering/RUNNING.md](docs/engineering/RUNNING.md#4-every-demo).

### Watch it

```bash
uv run pace demo carrier --cinematic     # 110 kg lidar walker on job A, live window
uv run pace demo blind-vs-lidar          # two walkers side by side on one clock
uv run pace demo carrier --headless      # same run, no window: prints the results
uv run pace film carrier                 # render an mp4 to data/interim/films/
uv run pace play                         # drive the course robot yourself (keys print at start)
```

`pace demo` with no name opens a menu of every demo. On macOS the live viewer re-launches itself under
`mjpython`; on Linux use `--headless` or `pace film` (set `MUJOCO_GL=egl` without a display).
Double-click launchers are in [demos/](demos/): `.command` for macOS, `.bat` for Windows.

## Reproduce the results

Every command writes a run folder `runs/<time>_<name>/` with `config.yaml`, `manifest.json`
(git commit, package versions, seeds, timings) and its outputs. Times are on a 14-core laptop.

| Result | Command | Time |
|---|---|---|
| Obstacle trials: blind / sense / predict / PACE at 0–4 obstacles per 10 m | `uv run pace chaos --seeds 10 --workers 4` | tens of minutes |
| Ground trials: 13 grounds, 6 edge layouts, 6 slopes, reflex and estimate | `uv run pace ground --seeds 20 --workers 4 --adapt runs/ground_models/ground_adapt_module.pt` | tens of minutes |
| Ground cost table, camera classifier, mixed-field crossings | `uv run pace ground-nav table`, `... classifier`, `... trials` | minutes each |
| Balance stress ladder | `uv run pace stress --seeds 30 --workers 4` | minutes |
| Walk table: 45 flat + 1,440 terrain walks | `uv run pace run configs/experiments/walk_log.yaml`, `... terrain_walks.yaml workers=4` | under 3 min |
| Course robot on job A, 54 runs | `uv run pace run configs/experiments/job_routes.yaml workers=4` then `uv run pace report routes` | about 8 min |
| Effort model and least-$ routes | see [data/README.md](data/README.md#re-running-a-study-script) | about 1 min |
| Train a walker (each step of the chain) | `uv run pace run configs/experiments/<name>.yaml`, e.g. `go1_hl_cool_lidar.yaml` | 8–16 min each |
| Report figures | `uv run python reports/final/make_figures.py`, `uv run pace report <name>` | seconds |

Experiments are YAML files in [configs/experiments/](configs/experiments/); override any field
on the command line (`uv run pace run <file> seed=3 workers=8`). Bad keys or values stop the run
with the field name before anything is simulated.

## How it works

```
① Terrain        ② Simulator         ③ Walker            ④ Walk table        ⑤ Models
USGS 1 m lidar → MuJoCo, payload, →  PPO policy,       → typed records,    → effort regression,
2 m grid, 30 m   motor torque and    83 inputs →         CSV / Parquet,      logistic fall and
patches, 5 cm    heat, 13 grounds    12 joint targets    DuckDB              stall hazards

⑥ Planner + cost                       ⑦ On the move
least-$ search on the 2 m grid    →    obstacle tracker (α-β) + 3 s command rollouts;
(time + kWh + fall risk), ground       grip and sinkage estimate (RMA-style) + slip reflex
map with keep-outs
```

| Stage | Code | What it does |
|---|---|---|
| Terrain | `pace.play` (Quincy window, routes), `pace.sim.heightfield`, `pace.terrain` | lidar window → planning grid, patches, simulator heightfield |
| Simulator | `pace.sim` (`go1`, `leaper`, `ground`, `chaos`, `stress`, `balance`) | robots with payload, motor heat, contact settings, 13 grounds, obstacles, stresses |
| Walkers | `pace.train` (`go1_ppo`, `go1_policy`, `sac`, `adapt`), `pace.gait` | PPO fine-tunes of the Go1 policy, SAC, CMA-ES gait tuning, ground estimator |
| Walk table | `pace.core.WalkRecord`, `pace.sim.walk`, `pace.data` | one typed row per walk, Parquet partitioned by site |
| Models, cost, planner | `data/interim/cost/scripts/` (effort model, route pricing), `pace.ground_nav` (ground cost table, classifier, Dijkstra with keep-outs) | the dollar price per route and the route that minimises it |
| On the move | `pace.chaos`, `pace.sim.rollout`, `pace.ground` | obstacle sensing, tracking, prediction, rollouts; slip reflex |
| Evaluation | `pace chaos`, `pace ground`, `pace ground-nav trials`, `pace stress`, `pace compare`, `pace report` | baseline vs PACE on the same routes and loads, figures |

`pace.terrain`, `pace.data`, `pace.models`, `pace.planner`, `pace.cost`, `pace.safety` and
`pace.eval` hold the typed interfaces each stage was designed against, with contract tests in
`tests/contracts/` (shown as `xfail`). The working versions grew inside the study scripts and
`pace.ground_nav` above; moving them behind these interfaces is listed in
[docs/project/ROADMAP.md](docs/project/ROADMAP.md).

### Engineering choices

- **Separation of concerns.** One package, `pace`, one subpackage per stage. Stages exchange only
  the typed records in `pace.core` (`WalkRecord`, `HeightTile`, `Route`, ...);
  `tests/unit/test_layering.py` fails the build if a stage imports another sideways.
- **Plug-in variants.** `pace.registry` maps names to factories for robots, walkers, terrains and
  planners, so a new one is one decorated function and every experiment can select it by name.
- **Reproducible runs.** Experiments are YAML files validated into dataclasses; `pace run` writes
  a run folder with the exact config and a provenance manifest. Parallel runs equal serial runs
  (tested).
- **Environment isolation.** `uv.lock` pins every dependency; the robot code is a git submodule at
  a fixed commit; external models are fetched at pinned commits; a [Dockerfile](Dockerfile)
  builds a headless Linux image; `pace doctor` checks a machine.
- **Error handling.** Invalid configs fail before any simulation; simulator tests skip cleanly
  without MuJoCo; training resumes from its last checkpoint (`resume=`); missing demo files are
  reported by `pace demo --check`.
- **Quality.** Ruff lint and format, 176 tests, CI on Ubuntu for every pull request
  ([.github/workflows](.github/workflows/)), a manual macOS job, and a wheel that bundles the
  configs (`uv build`).

## Repository layout

```
src/pace/            the package
  core/              shared typed records and interfaces (the contracts between stages)
  sim/               MuJoCo robots, payload, heightfield, grounds, obstacles, stresses, looks
  train/             PPO and SAC training, Go1 policy, ground adaptation module
  gait/              stock trot check and CMA-ES gait search
  terrain/ data/ models/ planner/ cost/ safety/ eval/   stage interfaces (see above)
  chaos.py ground.py ground_nav.py   obstacle, ground and terrain-aware walking studies
  play.py demo.py film.py compare.py report.py   live viewer, demos, films, figures
  cli/               the `pace` command;  registry.py, config.py, experiments.py, runs.py
configs/             metrics.yaml (one definition per metric), sites, prices, experiments/*.yaml
tests/               unit/ (no MuJoCo), sim/ (needs MuJoCo), contracts/ (stage interfaces)
runs/                trained walkers and run records shipped with the repo (runs/README.md)
data/                lidar, walk table, study scripts and their tables (data/README.md)
reports/             final report and talk, progress report, figures
docs/                project/, engineering/, process/, ai/ (index: docs/README.md)
demos/               double-click launchers for the demos (macOS)
third_party/ARC_RL   course robot code, pinned git submodule (MIT)
prototypes/          early experiments kept for reference
```

## Docs

| Doc | What it covers |
|---|---|
| [docs/project/STATUS.md](docs/project/STATUS.md) | every measured number with its run folder and command |
| [docs/project/CONCEPTS.md](docs/project/CONCEPTS.md) | each stage in plain words: what, why, where in the code |
| [docs/engineering/ARCHITECTURE.md](docs/engineering/ARCHITECTURE.md) | layers, registry, configs, run folders, scaling, deploying |
| [docs/engineering/GROUND_CHAOS.md](docs/engineering/GROUND_CHAOS.md) | the ground and obstacle models and their math |
| [docs/engineering/SETUP.md](docs/engineering/SETUP.md) | install on a new machine (macOS, Linux, Windows) |
| [docs/engineering/RUNNING.md](docs/engineering/RUNNING.md) | commands for every OS, robot, demo, study and helper script |
| [docs/README.md](docs/README.md) | index of every doc |

## Team

Jagannath Kamat and Henry Mitrano. The contribution statement is in the
[final report](reports/final/final_report.pdf), section 7.

## Credits

Course robot model and environments: [ARC-RL](https://github.com/CarloRomeo427/ARC_RL) (MIT).
Go1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3);
Go1 policy: [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)
(Apache-2.0). Terrain: USGS 3D Elevation Program 1 m lidar (public domain). Simulator:
[MuJoCo](https://mujoco.org). Full references: final report, section 8. License: [MIT](LICENSE).
