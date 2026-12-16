# Quincy Quarries: terrain, job A routes and robot runs

Everything here is **simulation only** (MuJoCo). Robot `leaper_phys` (stock ARC-RL Leaper scaled to
15 kg with 80 N·m motors), driven by ARC-RL's stock hand-made CPG trot (no trained weights) plus
the `pace play` steering trick. Routes come from a stand-in planner (the Oct 19 preview's method)
with an **ILLUSTRATIVE** slope-to-fall curve, not a learned model.

Terrain: USGS 3DEP 1 m bare-earth DEM, tile `USGS_1M_19_x33y468_MA_CentralEastern_2021_B21`
(lidar March-April 2021), 600 m window around UTM 19N (332200, 4678500), cached at
`data/raw/quincy/quincy_600m.npz`.

## Read in this order

| folder | what | key result |
|---|---|---|
| `01_terrain/` | 100 patches of 30 m walked for 30 s each (`patch_sweep_map.png`, `.csv`); maps of patches opened in `pace play` | 74 no falls, 10 with 1-2, 16 with 3+; falls follow the steep spots (quarry walls) |
| `02_job_A_plan/` | job A start/goal (in `configs/sites.yaml`), shortest vs least-cost route (`jobs_map.png`, `job_A_routes.json`) | shortest 360 m, least-cost 393 m (+9%) |
| `03_full_runs_16x/` | whole route at 16x speed, route drawn, minimap | least-cost 3 falls / 9 stalls / 26 min; shortest 32 / 25 / 30 min |
| `04_keypoint_reels_real_speed/` | **real speed, smooth camera**: start, quarter marks, the 2 steepest spots, goal; `.json` lists each clip's start time in the video | shortest crosses 41° and 36° spots, least-cost tops out near 8° |
| `05_fall_reels_real_speed/` | every fall: 5 s before, 1.5 s after, behind + side view; `.json` lists fall number, route meter, slope | review falls by number, e.g. "shortest fall 12" |
| `06_batch_payload_seeds/` | job A x 2 routes x payload 0/20/40% x 3 seeds (`jobA_batch_summary.csv`), map of all 340 falls | least-cost 2-8 falls per run, shortest 29-34 at every payload |
| `07_robot_vs_ground/` | 20 s each at real speed: stock Leaper on flat, `leaper_phys` on flat, `leaper_phys` on Quincy | the scaled robot trots about a third as far as the stock one (4.0 m vs 11.8 m in 20 s) |
| `08_balance_reflex/` | balance reflex off vs on: 36-run batch (`jobA_balance_batch.csv`: 2 routes x payload 0/20/40% x 3 seeds) and two side-by-side real-speed clips at fall sites | mean falls per run: least-cost 5.8 -> 0.3, shortest 32 -> 14; stalls rise (8 -> 17, 31 -> 48) and runs take 1-3 min longer |
| `09_side_by_side_full_routes/` | whole route, balance OFF vs ON side by side on one clock at 10x; live stats: route covered (m, %, bar), time, average speed, distance walked, falls, stalls, slope, nose angle; minimap with both robots | least-cost: off 26:01 / 3 falls, on 27:07 / 0 falls; shortest: off 29:53 / 32 falls, on 34:15 / 8 falls |
| `10_terrain_gait/` | terrain-aware gait: CMA-ES search per slope band (`search_round*_<band>.json`), 54-run job A batch stock / balance / terrain-aware (`jobA_modes_batch.csv`), side-by-side 10x videos stock vs terrain-aware with unaided-distance and gait-band stats | least-cost: 30.2 -> 12.3 min, falls 5.8 -> 1.0, stalls 8 -> 1.9, unaided 91% -> 98%; shortest: 33.2 -> 15.7 min, falls 32 -> 11, stalls 31 -> 17, unaided 65% -> 85% |
| `scripts/` | the exact scripts that made these files (run from the repo root with `uv run python`) | |

## Balance reflex (`--balance`, key 5 in `pace play`)

Every fall measured on job A was a backflip: the nose rises and the robot rolls onto its back in
about a second. The reflex reads the torso tilt and shortens both front legs as the nose rises
above its normal trotting attitude. It is off by default, so the stock trot is unchanged.
Tried and dropped: levelling the body in roll and pitch (no gain), lengthening the rear legs
(many more falls), easing the front push (no gain).

## Terrain-aware gait (`--terrain-gait` in `pace play`)

The stock trot is one fixed setting; on 3 cm bumps it gets about 0.6 m in 30 s on flat ground and
about 0.1 m up an 8-11° slope. The terrain-aware gait reads the ground slope from 0.5 m behind to
1.5 m ahead along the heading (from the height map) and picks one of five settings: steep
downhill (< -7°), mild downhill, flat (-2° to 2°), mild uphill, steep uphill (> 7°). A band must
hold 0.5 s before the gait switches. Each setting (stride rate and length, stance share, knee and
ankle lift, front push, joint stiffness, forward lean, balance reflex on/off) was found by
CMA-ES on made-up slopes with 0 and 40 % payload: 25 generations with a 2 m penalty per fall,
then 15 more with 10 m per fall. The settings take short quick strides with stiffer joints and
lean forward. Still a hand-made trot, not a learned policy.

## Words used

- **fall**: the environment's own fall check fired (torso too low or high above the ground under
  it). The robot is then stood up 1 m further along the route.
- **stall**: 20 s with no progress along the route (the stock trot walks in place on climbs of
  about 6-8°). The robot is moved on 1 m; counted separately from falls.
- **route covered** vs **walked**: route covered is progress along the planned line; walked is the torso's
  whole path (sway, side-steps and stepping in place on climbs count), so it is about twice as long.
- **assisted / unaided**: route meters skipped by stand-ups after falls and stalls; unaided = the
  share of the route the robot actually walked.
- **P(fall)** on maps and cards: from the ILLUSTRATIVE slope curve, not measured.

## Re-run

```bash
uv run pace play --robot leaper_phys --terrain quincy               # one 30 m patch, live
uv run pace play --robot leaper_phys --job A --route least_cost     # follow a route, live
uv run pace play --robot leaper_phys --job A --route shortest
uv run pace play --robot leaper_phys --job A --route least_cost --terrain-gait
```

The live window may sit on its first frame until it is clicked (macOS).
