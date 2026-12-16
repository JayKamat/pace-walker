# Roadmap

Four phases in order, no dates (master deck slide 67). Each phase ends at its checkpoint.
Where each piece lives is in [DECK_MAP.md](DECK_MAP.md). Tick a box in the PR that does it.

## 1. Build (+ Adapt): a walker that stays up under load, and a logger for every walk

**Checkpoint:** 1,000 walks logged from one command; steady at 40 % load. Feeds the progress report.

- [x] Repo skeleton, CI, setup on macOS, `pace doctor` (Jay)
- [x] Stock gait check: 3 presets × 3 loads × 5 seeds, CSV + summary + videos, `pace gait-check` (Jay)
- [x] Per-step log of the stock gait, `pace gait-check --log-steps` (Jay)
- [x] Data dictionary for the stock gait: fields, observation layout, reward terms (Jay)
- [x] Playable viewer for the stock gait, `pace play` (Jay)
- [x] Module contracts from slide 11 as stubs with first tests (Jay)
- [x] Structure for growth: `pace.core`, registry, experiment configs + `pace run`, run folders, `--workers`, wheel, release workflow, Dockerfile (Jay)
- [x] `sim.walk()` → `WalkRecord` for the stock trot on flat ground, and `pace walk-log` writing `walks.parquet` (Jay)
- [x] Physically scaled robot `leaper_phys` so a load changes speed, energy and falls (Jay)
- [x] `sim.walk()` on height tiles at all 8 headings, `pace walk-terrain` (Jay)
- [ ] SAC walkers (Jay). Flat-ground base and load fine-tune trained (see STATUS); terrain and route following to come
- [ ] Terrain tiles for 3–4 public sites: `terrain.load_site`, roughness, step height (Henry)
- [x] Heightfield terrain under the Leaper, 5 cm cells against a 0.45 m leg (Jay)
- [ ] Real lidar tiles handed to the simulator as height grids (Jay + Henry). Quincy patches and a
  job A corridor already walk in `pace play` via a direct tile read; the walk table still needs `load_site`
- [ ] CMA-ES-tuned trot as the baseline walker, `pace.gait.search` (Jay). First pass: per-slope-band
  settings behind `pace play --terrain-gait` (see STATUS)
- [x] Base SAC walker, 3 seeds × 1M steps, flat ground (Jay, `pace.train`)
- [x] Load fine-tune with the 90 % stop rule, flat ground (Jay, `pace.train.finetune`)
- [x] 1,000+ walks logged from one command (1,440 on made-up tiles, `terrain_walks.yaml`) (Jay)
- [ ] Slot 23 dataset summary, with real-site walks (Jay + Henry)

## 2. Learn: predict fall chance, energy and speed for any tile, heading, load and walker

**Checkpoint:** calibrated models, running end to end. Feeds the progress report.

- [ ] Walk table storage: `data.append` / `data.query` over Parquet + DuckDB (Henry)
- [ ] Semantic layer from `configs/metrics.yaml` as DuckDB views (Henry)
- [ ] Tile features and k-means terrain classes; DBSCAN unknown flag (Henry)
- [ ] Logistic and boosted-tree models, calibration, leave-one-site-out scores (Henry)
- [ ] Slots 30, 31 (walker), 38, 39, 40 (models) (Jay, Henry)
- [x] Progress report: `reports/progress_report/` (both)

## 3. Optimize: plan routes and price jobs in dollars

**Checkpoint:** planner + cost per job on 3–4 sites; all results in. Feeds the final talk and report.

- [ ] A* over tile × 8 headings, plus Dijkstra, weighted A*, shortest path, slope cut-off (Henry)
- [ ] Value-iteration check against the full MDP (Henry)
- [ ] Cost per job and best-fit map, prices with sources (Henry)
- [ ] Safety guards: keep-outs, load limit, unknown terrain never priced (both)
- [ ] Slots 48, 49, 56, 57 (Henry)

## 4. Test and ship: prove it on a site never used before, then package it

**Checkpoint:** held-out site run; code and report frozen.

- [ ] Held-out site evaluation with 95 % intervals, `pace eval run` (both)
- [ ] Failure gallery videos (Jay)
- [ ] Slots 65, 66 (both)
- [x] Release checklist (slide 64), README, tests covering most functions (Jay)
- [x] Final talk and final report: `reports/final/` (both)

## Where the plan ended (final submission)

The project changed course as results came in. What replaced each open box above:

| Open box | What happened |
|---|---|
| SAC walkers; CMA-ES trot | SAC walked flat ground only and could not steer. The walkers became PPO fine-tunes of a pretrained Go1 policy (`pace.train.go1_ppo`), then a heavy carrier with real motor limits and a lidar walker. CMA-ES survives as the terrain-aware trot settings in `pace play --terrain-gait`. |
| Terrain tiles, real lidar tiles in the simulator | Quincy job A lidar (USGS 3DEP 1 m) walked as height grids, 21,600 patch walks; `terrain.load_site` for more sites was not built. |
| Walk table storage, semantic layer, tile features, models | Done as study scripts under `data/interim/cost/scripts/` (walk table CSV/Parquet, least-squares and logistic effort models, held-out patch R²); the `pace.data` / `pace.models` interfaces stay stubs with contract tests. |
| A* / Dijkstra, cost per job, safety guards | Dijkstra (A* with a zero heuristic) over a 2 m grid with 8 headings in `route_cost.py`, job A routes priced in dollars; keep-outs for risky ground and steep slopes in `pace.ground_nav`. Value iteration and the `pace.planner` / `pace.cost` modules were not built. |
| Held-out site evaluation | Not done: one site (Quincy). Held-out tests are held-out patches, seeds and random fields instead. |
| Failure gallery | Films from `pace film` and the demos (`pace demo`), including falls. |

Results and their status labels: [STATUS.md](STATUS.md). The final report:
[reports/final/final_report.pdf](../../reports/final/final_report.pdf).

