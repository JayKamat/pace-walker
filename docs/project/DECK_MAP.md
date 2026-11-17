# Deck map: master deck → repo

How the 81-slide master deck (`PACE_Master_Deck.pptx`, guide: *PACE Master Deck Guide.pdf*)
maps onto this repository. Each deck section has a home here: a package, a command, and the
data slot it will fill. Phases and checklists are in [ROADMAP.md](ROADMAP.md). The idea behind
each slide, in plain words, is in [CONCEPTS.md](CONCEPTS.md); the deck's speaker notes carry
the same text in a `CONCEPT · CODE · STATUS` block.

Status: **done** = works today and is tested · **stub** = signature, docstring and first test
in place (xfail), science not written · **planned** = nothing in the repo yet.

## Sections

| Deck section | Slides | Package / file | Command | Fills data slot | Owner | Status |
|---|---|---|---|---|---|---|
| START | 1–4 | `README.md` | — | — | Jay | done |
| WHY | 5–9 | — (story, references) | — | — | both | — |
| SYSTEM | 10–15 | `pace.core` (contracts, slide 11), `pace.registry`, `pace.config` + `configs/` (slide 13 semantic layer, experiments), `pace.runs` (slide 14 reproducible), `pace.parallel`, `tests/`, CI, [ARCHITECTURE.md](../engineering/ARCHITECTURE.md) | `pace doctor`, `pace run`, `pytest` | — | Jay | done (contracts are stubs) |
| BUILD: terrain | 16, 18 | `pace.terrain` (`site.load_site`, `features`, `lidar`) | `pace terrain fetch` (planned) | 39 (with LEARN) | Henry | stub (a direct Quincy tile read in `pace play --terrain quincy` stands in) |
| BUILD: sim + logger | 16, 17, 19–22 | `pace.sim` (`leaper.make_env`, `episode.run_episode`, `rollout.walk` → `core.WalkRecord`) | `pace walk-log` → `data/processed/walks/site=<site>/` | 23 | Jay | done on flat ground and on made-up height tiles at 8 headings (`pace walk-terrain`, robot `leaper_phys`); real tiles and SAC to come |
| BUILD: stock gait evidence | 21, 22 | `pace.gait.cpg_check`, `pace.play`, `pace.report` | `pace gait-check [--video] [--log-steps]`, `pace play`, `pace report load` → `reports/figures/slide22_load_effect.png`, `pace report dataset` → `slot23_dataset.png`, `pace run configs/experiments/job_routes.yaml` + `pace report routes` → `jobA_routes.png` | 22 (re-run), 23 | Jay | done |
| ADAPT: CPG baseline + CMA-ES | 28 | `pace.gait` (`search.py`) | `pace gait search` (planned) | 31 | Jay | stub; first pass: per-slope-band settings found by CMA-ES behind `pace play --terrain-gait` (PRELIMINARY) |
| ADAPT: SAC walker + load fine-tune | 24–27, 29 | `pace.train` (`env.LoadEnv`, `sac.train_sac`, `sac.SacWalker`, `finetune.finetune`) | `pace run configs/experiments/sac_train.yaml`, then `sac_finetune.yaml` | 30, 31 | Jay | base + load fine-tune trained on flat ground (3 seeds); terrain and figures to come |
| LEARN: walk table + semantic layer | 13, 32 | `pace.data` (`store.append/query`, `semantic.py`), `configs/metrics.yaml` | `pace report dataset` (planned) | 23 | Henry | stub |
| LEARN: features, classes, models | 33–40 | `pace.models` (`fall.fit/predict`), `pace.terrain.features` | `pace model fit` (planned) | 38, 39, 40 | Henry | stub |
| OPTIMIZE | 41–49 | `pace.planner` (`astar.py`) | `pace plan` (planned, slide 7) | 48, 49 | Henry | stub (`pace.play.grid_routes` stands in for `pace play --job A`) |
| COST | 50–57 | `pace.cost` (`job.cost_per_job`, `step_cost.py`), `configs/prices.yaml` | `pace cost` (planned) | 56, 57 | Henry | stub |
| SAFETY | 58–60 | `pace.safety` (`guards.py`, `SIM_ONLY_LABEL`) | (inside `pace plan`) | — | both | stub |
| TEST | 61–66 | `pace.eval` (`run.run`) | `pace eval run --site <held-out>` (planned) | 65, 66 | both | stub |
| PLAN | 67–71 | [ROADMAP.md](ROADMAP.md), `reports/progress_report/` | — | 71 | both | in progress |
| STUDY | 72–77 | — (glossary, questions, lecture map) | — | — | both | — |
| APPENDIX | 78–81 | [DATA_DICTIONARY.md](../engineering/DATA_DICTIONARY.md), `runs/` outputs | — | — | both | in progress |

## The 13 data slots

Each finished slot gets a figure in `reports/figures/slotNN_<name>.png`, then the deck chip
moves from TO FILL to PRELIMINARY (VERIFIED only after the held-out run).

| Slot | Title | Made by | From | Used in |
|---|---|---|---|---|
| 23 | Dataset summary after the first logging run | `pace report dataset` (done: `slot23_dataset.png`, PRELIMINARY; flat floor and made-up tiles, real tiles to come) | `walks.parquet`, `tiles.parquet` | R F |
| 30 | Learning curves: base walker and load fine-tune | `pace report curves` | ARC-RL training logs under `runs/` | R F |
| 31 | Loaded vs unloaded: what the fine-tune bought | `pace report walker` | `walks.parquet` (walker in sac_ft, cpg_cma) | R F |
| 38 | Model comparison on the validation sites | `pace report models` | leave-one-site-out scores | R F |
| 39 | Terrain classes on the map | `pace report classes` | `tiles.parquet` | R |
| 40 | Where the model is wrong | `pace report errors` | validation predictions | R |
| 48 | Planners compared on every site | `pace report planners` | planner runs | R F |
| 49 | Risk vs distance with the learned model | `pace report risk` | planner runs + model | R F |
| 56 | Best-fit map from our own walks | `pace report bestfit` | cost model + walks | R F |
| 57 | Sensitivity with measured ranges | `pace report sensitivity` | cost model | F |
| 65 | Held-out site: PACE vs the baseline | `pace eval run` | held-out site | F |
| 66 | Failure gallery from the final run | `pace eval run --video` | held-out site videos | F |
| 71 | Feedback we got, and what we changed | by hand | `reports/progress_report/feedback.md` | R |

`pace report dataset` exists; the other `pace report …` commands are planned, names follow the
deck. Not a data slot: `pace report pipeline` draws the pipeline diagram (`pipeline.png`, deck
slide 10) from the stage list in `pace.report.PIPELINE`; update that list when a stage's status changes.

## Deliveries (deck slide 3)

| Delivery | Slides | Folder |
|---|---|---|
| Progress report (≤ 4 pages) | 69, 10, 23, 21, 22, 30, 38, 68, 71 | `reports/progress_report/` |
| Final talk (5–10 slides) | 4, 5, 10, 27, 41, 52, 65, 58 + best filled slots | `reports/final/` |
| Final report (4–5 pages) | 10, 11, 25, 34, 43, 44, 62, 59, 80 | `reports/final/` |
| Code repository | 11, 12, 13, 14 | this repo |

## Deck numbers to update (re-run on Jay's Mac, 29 Oct, simulation only)

Re-running the deck's evidence on an Apple Silicon Mac (MuJoCo 3.17, ARC-RL `abca8c8`) mostly
matches, with these differences worth fixing in the deck:

| Slide | Deck says | Re-run gives | Source |
|---|---|---|---|
| 21, 69, 78 | zigzag course: fell at 23.8 s | zigzag completes 4/4 waypoints, no fall (36.7 s) | `prototypes/arc_stress_lab/poc_steering.py` |
| 21, 32 | rubble 5 cm 3/5 crossed; rubble 8 cm 0/5; step 8 cm 0/5 crossed, 4/5 fell | 4/5; 1/5; 1/5 crossed, 3/5 fell (other rows identical) | `poc_terrain_regions.py` |
| 22, 27, 78 | fast trot speed 0.739 / 0.701 / 0.677 m/s at 0 / 20 / 40 % | 0.744 / 0.689 / 0.656 m/s | `pace gait-check` |
| 15, 16, 22, 78 | ≈ 1,900 "physics steps" a second | ≈ 5,500 env steps (0.05 s each) a second on one core. The deck's 1,900 matches env steps, not 2 ms physics steps, on the cloud CPU | `poc_leg_loss_and_shove.py` (0.18 ms per step) |
| 15, 78 | SAC ≈ 70 training steps a second | SAC update alone: 3.6 ms (≈ 280 a second); full training rate not re-timed yet | `bench_sac_update.py` |
| 17 | torso stands at about 0.41 m | walks at 0.43 m mean (0.395–0.496) | `pace gait-check --log-steps` |

Also new and worth a line on slide 22 or 26: the reward's clock (1.2 Hz) and target speed
(0.6 m/s) match the *medium* preset, so medium scores 18 % more reward than fast while fast
walks 18 % further; and the front feet touch the ground only ≈ 11 % of the time
(see [DATA_DICTIONARY.md](../engineering/DATA_DICTIONARY.md)).
