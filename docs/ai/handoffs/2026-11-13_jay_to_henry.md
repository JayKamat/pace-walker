# Handoff 2026-11-13: Jay → Henry

For Henry and his assistant. Read [AGENTS.md](../../../AGENTS.md) and
[STATUS.md](../../project/STATUS.md) first. Every number here is **simulation only**.

## 1. Summary

The Quincy job A table now reproduces from the repo with one command, and three report figures
exist: the dataset summary (deck slot 23), the job A routes × trots comparison, and the pipeline
diagram. Nothing in your modules was touched.

## 2. What landed

One PR from `claude/project-thread-3l0q9w` into `dev` (plan step N2, issue #7 steps 1.5.2 to
1.5.5): experiment `job_routes` (config, runner, YAML), `pace.play.follow_route`, and
`pace report dataset | routes | pipeline`.

## 3. Numbers (PRELIMINARY)

Job A, `leaper_phys`, 9 runs per row (3 loads × 3 seeds), run `20261113_232406_job_routes`
(Linux container). The earlier Mac batch agrees within about 1 min and 1 fall per row.

| route | trot | time to goal | falls | stalls | unaided |
|---|---|---|---|---|---|
| least cost | stock | 30.1 min | 5.8 | 7.9 | 91 % |
| least cost | balance reflex | 31.3 min | 0.9 | 16.8 | 89 % |
| least cost | terrain-aware | 12.6 min | 1.2 | 3.4 | 97 % |
| shortest | stock | 33.2 min | 32.3 | 30.7 | 65 % |
| shortest | balance reflex | 36.1 min | 15.6 | 47.1 | 65 % |
| shortest | terrain-aware | 16.1 min | 10.4 | 19.0 | 84 % |

Walk table for the fall model: 1,440 `site=synth` walks plus 45 flat walks, 15 columns.

## 4. How to run it

```bash
uv run pace run configs/experiments/payload_check.yaml workers=4   # 45 flat walks, seconds
uv run pace run configs/experiments/terrain_walks.yaml workers=4   # 1,440 walks, about 2.5 min
uv run pace run configs/experiments/job_routes.yaml workers=4      # 54 route runs, about 8 min
uv run pace report dataset     # reports/figures/slot23_dataset.png
uv run pace report routes      # reports/figures/jobA_routes.png (newest job_routes run)
uv run pace report pipeline    # reports/figures/pipeline.png
```

Each `pace run` writes `runs/<timestamp>_<name>/` with `config.yaml`, `manifest.json` (git
commit, versions) and its results, so the Method section can cite a run folder for every number.

## 5. Seams and stand-ins

No seam changed. The stand-ins are the same two as in the 2026-11-12 handoff
(`fetch_quincy_window`, `grid_routes` + `illustrative_risk` in `pace.play`). When your planner
replaces `grid_routes` inside `quincy_job()`, `job_routes.yaml` re-runs the table on your routes
with no other change. `pace.report.PIPELINE` holds each stage's status for the diagram; change
`stand-in` or `stub` to `works` in the PR that lands the stage.

## 6. Next steps

**Henry:** N3 logistic fall model on the walk table (features: slope, heading, load; the
slope × heading panel of slot 23 shows the signal), then N5 real tiles.
**Jay:** progress report Summary and Architecture (N4), then the SAC ladder (N6).

## 7. Open questions

Unchanged from 2026-11-12, plus the research question and H1 to H4 wording to agree together.

## 8. Gotchas

- `job_routes` needs the lidar window; the first run downloads it to `data/raw/quincy/`.
- Route results differ slightly between macOS and Linux (contact physics), so quote the run
  folder with each number.
