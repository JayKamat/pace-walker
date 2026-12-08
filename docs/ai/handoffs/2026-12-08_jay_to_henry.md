# 2026-12-08 Jay to Henry: chaos obstacles and ground chaos

## Summary

Two simulation features on the 110 kg heavy carrier (cooled knees, lidar walker
`go1_lidar_best.pt`): moving and pop-up obstacles that the walker sees with lidar, tracks and
steers around, and 13 ground types under each foot (ice, mud, sand, loose rock, ...) with slip
and sinkage. A slip reflex is the adaptation that works; retraining on random ground did not.
Everything is HYPOTHETICAL, PRELIMINARY, simulation only.

## What landed

- Branch `jay/ground-chaos` (stacked on `jay/chaos-obstacles`), one PR into `dev`. Both
  branches start from `dev` after PR #27, so no conflicts expected.
- Code: `pace.sim.chaos` (spawner, looks, obstacle lidar, tracker, `Avoider`), `pace.chaos`
  (trips, `ChaosPanel`, films), `pace.sim.ground` (`GROUNDS`, `GroundMap` layouts, `GroundEnv`,
  `SlipGovernor`), `pace.ground` (cases, walks, metrics, `GroundPanel`, films), CLI `pace chaos`
  and `pace ground`, configs `go1_hl_cool_ground.yaml` (+ `_v2`). `Go1Env.substep_hook` runs the
  ground model every 4 ms step.
- Docs: STATUS.md (two new sections with full tables), `docs/engineering/GROUND_CHAOS.md`
  (all ground math), CONCEPTS.md rows, figures in `reports/figures/` (`chaos_carrier110.png`,
  `ground_*`).

## Numbers (PRELIMINARY, simulation only)

Chaos obstacles, run `20261207_061125_chaos`, 110 kg, 122 m of job A, 10 trips per point:

| Mode | Obstacles hit | Falls/trip at 4 per 10 m |
|---|---|---|
| blind | 52 % | 7.7 |
| avoids, no motion estimate | 19 % | 2.1 |
| avoids predicted paths | 2.5 % | 1.2 |
| PACE (+ load-priced bubble, x2.29 at 110 kg) | 1.6 % | 2.0 |

PACE: 0 hits at 0.5-1 obstacles per 10 m; at 4 per 10 m no better than prediction and more
falls (dodging itself causes falls). Empty, PACE equals prediction.

Ground chaos, runs `20261207_214016_ground` and `20261207_234222_ground`, 2,000 walks, 25 cases:

| Walker | Falls, all cases | Mixed 7-ground course | Speed kept | Median CoT |
|---|---|---|---|---|
| as trained | 48 % | 85 % | 82 % | 1.32 |
| + slip reflex | 32 % | 20 % | 62 % | 1.60 |
| ground-trained v1 | 46 % | | 78 % | 1.58 |

Ice at 110 kg: 100 % falls (85 % with the reflex), unsolved. Ground training v2 got worse and
was stopped at iteration 627.

## How to run it

```bash
uv run pace chaos --seeds 10 --workers 4                         # obstacle trials -> chaos_carrier110.png
uv run pace chaos --load-kg 60 --densities 1,2 --modes predict,pace
uv run pace ground --seeds 20 --workers 4                        # ground trials, with and without reflex
uv run pace ground --after <ground_walker.pt> --only edge        # compare a retrained walker on edge layouts
uv run pace run configs/experiments/go1_hl_cool_ground.yaml      # ground fine-tune (PPO)
uv run pytest tests/sim/test_chaos.py tests/sim/test_ground.py tests/unit/test_chaos_planning.py tests/unit/test_ground_models.py
```

Films and charts (not in git): `/mnt/project-files/films/chaos_*`, `films/chaos_full_trip/`,
`films/ground_chaos/`.

## Seams and stand-ins

- No seam changed (`WalkRecord`, `HeightTile`, route as `(x, y)` points are untouched).
- `Go1Env` gained an optional `substep_hook`; default `None` keeps old behaviour.
- Stand-ins: the obstacle lidar is an ideal 8-layer 360 degree sensor with noise and dropouts;
  ground parameters are textbook values, not measured soil.

## Next steps

- Jay: use the reflex result and the chaos table in the final deck; decide whether to try an
  RMA-style slip estimate (short joint history as input) or leave ice as future work.
- Henry: check the ground numbers against your fall model's terrain classes if you want them
  in the planner; otherwise no action needed.

## Open questions

- Ship the slip reflex on by default in `pace play`, or keep it as an option?

## Gotchas

- `mj_multiRay` misses mocap bodies (use `mj_ray`); `mj_ray` skips alpha-0 geoms; mocap geoms
  need mass 0 or `env.robot_kg` breaks.
- MuJoCo soft-contact depth tracks acceleration, not force, so sinkage is done as plastic
  Bekker sinkage from `mj_contactForce`. Reset must clear leftover `qfrc_applied`.
- Training stalls while films render on the same machine.
