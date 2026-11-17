# Handoff 2026-11-12: Jay → Henry

For Henry and his assistant. Read [AGENTS.md](../../../AGENTS.md) first (rules for both
assistants), then [STATUS.md](../../project/STATUS.md), then this. Every number here is
**simulation only**.

## 1. Summary

The robot now walks on **real lidar ground** (Quincy Quarries, USGS 3DEP 1 m) and **follows a
planned route** across it. On a proposed job that crosses the quarry walls, the least-cost route
beats the shortest on time, falls and stalls, which is the PACE argument shown in the
simulator. Two add-ons make the walking itself better: a balance reflex (stops backflips) and a
terrain-aware gait (switches trot settings by the slope ahead). Two pieces are stand-ins for
your modules (`lidar.read_window` and `pace.planner`); section 5 names exactly what to replace.

## 2. What landed

| PR | Branch → base | State | What |
|---|---|---|---|
| #19 | `claude/project-thread-czelrk` → `dev` | merged | task 1.1: `leaper_phys` (15 kg, 80 N·m), boxed payload, made-up height tiles at 8 headings, `pace walk-terrain`, `pace report load` |
| #20 | `claude/project-thread-xocfrn` → `dev` | open, needs your review | this handoff: Quincy ground, job A routes, balance reflex, terrain-aware gait, docs |
| #21 | `dev` → `main` | open, **hold** | `main` moves only at milestones; merge after #20 at the progress report (see WORKFLOW.md) |

Issues touched: #3 (1.1, sim), and groundwork for #4 (1.2 terrain), #5 (1.3 CMA-ES trot),
#10 (2.1 planner).

## 3. Numbers (PRELIMINARY, simulation only)

**Job A** (`configs/sites.yaml`, PROPOSED): start (331915, 4678605) → goal (332275, 4678605),
UTM 19N, crossing the quarry walls. Shortest route 360 m; least-cost route 393 m (+9 %), from
the stand-in planner with an ILLUSTRATIVE slope-to-fall curve.

Robot `leaper_phys`, payload 0 / 20 / 40 % of body mass, 3 seeds each (9 runs per row,
means). After a fall, or 20 s with no progress (a *stall*), the robot is stood up 1 m further
along the route. *Unaided* = share of the route it actually walked.

| route | trot | time to goal | falls | stalls | unaided |
|---|---|---|---|---|---|
| least cost | stock | 30.2 min | 5.8 | 8.0 | 91 % |
| least cost | balance reflex | 31.3 min | 0.3 | 17.4 | 89 % |
| least cost | terrain-aware | 12.3 min | 1.0 | 1.9 | 98 % |
| shortest | stock | 33.2 min | 32.0 | 30.6 | 65 % |
| shortest | balance reflex | 35.9 min | 14.2 | 48.1 | 65 % |
| shortest | terrain-aware | 15.7 min | 11.0 | 16.9 | 85 % |

Other findings:

- **Patch sweep:** 100 patches of 30 m across a 600 m window, 30 s trot each. 74 had no falls,
  10 had 1-2, 16 had 3+. Falls follow the steep spots (90th-percentile slope), i.e. the quarry
  walls, more than the mean slope. This is useful signal for your fall model features.
- **Every fall on job A was a backflip** (the nose rises and the robot rolls onto its back), mostly
  going downhill. That's why the balance reflex shortens the front legs as the nose rises.
- **The stock trot barely moves on 3 cm bumps** (about 0.6 m in 30 s) and gets about 0.1 m up an
  8-11° slope. The terrain-aware settings reach about 18 m and 5 m in the same tests.
- **The scaled robot is slow:** about 0.2 m/s on flat ground versus about 0.6 m/s for the stock
  0.22 kg Leaper.

## 4. How to run it

```bash
git fetch origin && git switch claude/project-thread-xocfrn   # until #20 merges, then dev
uv sync --all-extras && uv run pace doctor
uv run pytest                                                 # 68 passed, 8 xfailed
uv run pace play --robot leaper_phys --terrain quincy         # 30 m lidar patch, live
uv run pace play --robot leaper_phys --job A --route least_cost --terrain-gait
uv run pace play --robot leaper_phys --job A --route shortest --balance
```

The first `--terrain quincy` or `--job` run downloads a 600 m window of the lidar tile
(HTTP range reads, a few MB) to `data/raw/quincy/quincy_600m.npz`.

The batches and videos behind section 3 are in Jay's local `data/interim/quincy/` (README index,
the exact scripts in `scripts/`). Jay will share the folder on the team Drive. Turning the
batch script into a `pace run` experiment is an open item.

## 5. Seams and stand-ins

**Seams** (change only in a PR both approve):

- `pace.sim.heightfield.HeightTile(site, tile_id, z, cell_m)`: `z[row, col]` in meters, square,
  no NaN; row 0 = **south**, x = east, y = north, centred on the patch. `refine()` resamples to
  5 cm for the feet.
- `pace.sim.heightfield.grid_patch(z, cell_m, row, col, size_m, scale=1, site=...)`: cuts a
  square from a **GeoTIFF-order** grid (row 0 = north) with its NW corner at (row, col), flips
  it, subtracts the minimum and refines it. Your `load_site` can hand its window straight to
  this.
- **Route**: a list of `(x, y)` world points in meters, with the robot spawn as the origin. The
  simulator always spawns at the west edge of the corridor facing east, so a job must head
  roughly east for now. `pace.play.RouteFollower` follows any such list.

**Stand-ins in Jay's `pace.play`, marked `hack:`, waiting for your modules:**

| Stand-in | Waits for | What it does | How to swap |
|---|---|---|---|
| `fetch_quincy_window()` | `pace.terrain.lidar.read_window` | rasterio `/vsicurl/` read of a 600 m window around (332200, 4678500), saved as `.npz` (`z`, `cell_m`, `west_m`, `north_m`) | implement `read_window`, then make `fetch_quincy_window` call it (same return fields) |
| `grid_routes()` + `illustrative_risk()` | `pace.planner` (#10) and `pace.models.fall` (#6) | Dijkstra on 2 m cells: shortest vs least-cost with cost = length + λ·(−ln(1 − p)), p from the preview's slope curve (1e-4 flat, 0.5 at 30°), λ = 100 m | in `quincy_job()`, replace the `grid_routes(...)` call with your planner; keep returning world `(x, y)` points (UTM minus the `origin` computed there) |

Nothing else in your modules was touched. `src/pace/terrain/*`, `planner`, `models`, `data` and
`cost` are still your stubs.

## 6. Next steps

**Henry (with your assistant):**

1. Review PR #20, mainly the seams in section 5 and the stand-in table.
2. #4 (1.2): `lidar.read_window` and `site.load_site`. Quincy is the test case; check that
   `grid_patch` on your window matches `fetch_quincy_window`.
3. #6 (1.4): the patch sweep suggests 90th-percentile slope as a feature. The 1,440
   `site=synth` walks from #19 are ready in the walk-table format.
4. #10 (2.1): a planner that returns routes in the seam format, so `pace play --job` can run
   it unchanged.

**Jay:**

1. Turn the job A batch into a `pace run` experiment (config + runner + YAML) so the section 3
   numbers reproduce from the repo.
2. #5 (1.3): fold the per-band gait search into `pace.gait.search` and re-tune on real
   patches, not just made-up slopes.
3. Log real-terrain walks into the walk table once `load_site` exists.

## 7. Open questions (both)

- Is **job A** the one to show in the progress report? Should we add a second job on another
  site?
- `configs/prices.yaml` is all null. We need `fall_usd` and the hourly rates (with sources)
  before any dollar figure.
- Which site is held out for the final test (`split: test`)? Quincy is `train`.
- Should a stall (robot can't climb) count as a fall in the cost, or as time only?

## 8. Gotchas

- macOS: the `pace play` window can sit on its first frame until it's clicked.
- One `mujoco.Renderer` per process when recording video on macOS. A second one renders
  garbage.
- Large terrains need a smaller near-clip plane; `PlaySession` sets it when it's given a tile.
- The tile metadata gives **no vertical accuracy**. The 1 m DEM smooths out rocks smaller than
  about 1 m, so real falls are likely higher than the simulator shows.
