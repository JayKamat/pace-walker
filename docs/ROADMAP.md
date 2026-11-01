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
- [ ] `sim.walk()` on terrain tiles and all 8 headings; SAC walkers (Jay)
- [ ] Terrain tiles for 3–4 public sites: `terrain.load_site`, roughness, step height (Henry)
- [ ] Heightfield terrain under the Leaper, scaled to leg length (Jay + Henry)
- [ ] CMA-ES-tuned trot as the baseline walker, `pace.gait.search` (Jay)
- [ ] Base SAC walker, 3 seeds × 1M steps (Jay, `pace.train`)
- [ ] Load fine-tune with the 90 % stop rule (Jay, `pace.train.finetune`)
- [ ] 1,000 logged walks → slot 23 dataset summary (Jay + Henry)

## 2. Learn: predict fall chance, energy and speed for any tile, heading, load and walker

**Checkpoint:** calibrated models, running end to end. Feeds the progress report.

- [ ] Walk table storage: `data.append` / `data.query` over Parquet + DuckDB (Henry)
- [ ] Semantic layer from `configs/metrics.yaml` as DuckDB views (Henry)
- [ ] Tile features and k-means terrain classes; DBSCAN unknown flag (Henry)
- [ ] Logistic and boosted-tree models, calibration, leave-one-site-out scores (Henry)
- [ ] Slots 30, 31 (walker), 38, 39, 40 (models) (Jay, Henry)
- [ ] Progress report: `reports/progress_report/` (both)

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
- [ ] Release checklist (slide 64), README, tests covering most functions (Jay)
- [ ] Final talk and final report: `reports/final/` (both)
