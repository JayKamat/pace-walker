---
title: "PACE: Payload-Aware, Cost-Efficient Walking over Real Terrain"
subtitle: "CS 5130 progress report · Theme 4: Reasoning, Search and Decision Systems"
author: "Jagannath Kamat, Henry Mitrano"
---

<p class="meta">Code: <a href="https://github.com/JayKamat/pace-walker">github.com/JayKamat/pace-walker</a> (branch <code>dev</code>). Every result in this report comes from simulation only and is preliminary.</p>

## 1. Summary

**Goal.** PACE answers one question: how and where should a four-legged robot walk with a load so that each delivery job costs the least, and for which jobs is walking a good fit at all? The system takes public lidar terrain, a start, a goal and a payload. It returns a route, the walker settings to use on it, and the expected falls, time and cost of the job. One currency ties the parts together: cost = energy + time + (cost of a fall) × (risk of a fall).

**Research question.** For a legged robot carrying a load over real lidar terrain, does choosing the route by fall risk and adapting the gait to the ground lower falls and cost per job, compared with the shortest route and one fixed gait, and for which jobs is it cheaper than a drone? Drones are treated as a complementary option; the aim is a map of which jobs suit which machine.

**Status since the proposal.** The first half of the pipeline runs end to end from single commands, and the second half runs on two small stand-ins that are clearly marked in the code.

- A physically scaled robot (15 kg, 80 N·m motors) on which a load changes speed, energy and falls. The stock model could not show this.
- A walk table of 1,485 logged walks (15 columns each) from one command, with a run folder that records the settings and code version behind every number.
- Real ground in the simulator: a 600 m window of USGS 1 m lidar at Quincy Quarries, MA, with the robot following a planned route across it.
- A first baseline-versus-proposed result on real terrain (Section 4): the least-cost route cuts falls from 32.3 to 5.8 per run for 9 % more distance, and a terrain-aware gait cuts time to goal from 30.1 to 12.6 minutes.
- Not built yet: the learned fall model, the A* [7] planner over (tile, heading), the dollar cost model, the learned (SAC [6]) walker and the held-out site evaluation.

## 2. Architecture

![The PACE pipeline. Colour and the word in each box give the status of that stage today.](../figures/pipeline.png)

PACE is one Python package, `pace`, with one subpackage per pipeline stage (Figure 1). Four design choices keep the stages independent and the results reproducible.

**Typed contracts between stages.** Stages exchange a small set of record types defined in `pace.core`: `WalkRecord` (one simulated walk), `HeightTile` (terrain handed to the simulator), `TileGrid` (terrain features), `Route`, `CostBreakdown` and `EvalReport`. A stage never imports another stage sideways. A unit test scans every import and fails the build if the rule is broken, so the modules can be developed and swapped separately.

**Registries for variants.** Robots, walkers, terrains and planners are registered by name. A new walker (for example the SAC policy) is one decorated function, and every experiment can then select it by name in its settings file.

**Experiments as validated files.** Each experiment is a YAML file checked against a typed config. Unknown keys and out-of-range values are errors, so a typo cannot silently fall back to a default. `pace run <experiment>.yaml` writes a run folder holding the exact settings, the git commit, package versions, seeds, timings and outputs. Every number in this report cites a command that rebuilds it.

**One definition per metric.** Fall, energy, cost of transport, speed and cost per job are each defined once in `configs/metrics.yaml` and used the same way by the logger, the figures and the tests.

| Stage | Built and tested | Remaining work |
|---|---|---|
| Terrain | Lidar window read, height grid to simulator tile (5 cm cells), slope feature | Tiles and features for 3 to 4 sites, one held out |
| Simulator | Scaled robot with boxed payload, heightfield ground, one shared episode loop, parallel runs | Walks on real tiles logged into the walk table |
| Gait | Stock trot, balance reflex, terrain-aware trot (five slope bands, tuned with CMA-ES) | SAC walker and payload fine-tune |
| Walk table | Parquet table partitioned by site, three experiments that fill it | DuckDB store and metric views |
| Risk model | Interface and first test | Logistic fall model, calibration, leave-one-site-out scores |
| Planner | Stand-in: Dijkstra on 2 m cells, shortest and least-cost routes | A* over (tile, 8 headings) with the learned risk, baselines |
| Cost | Formula and interface | Sourced prices, cost per job, comparison with a drone |
| Evaluation, safety | Interface and first test | Held-out site with 95 % intervals, keep-out and load guards |

Engineering status: 83 automated tests pass (unit, simulator and contract tests), lint and tests run in CI on every pull request, the package builds as a wheel with its configs, and a Dockerfile exists for headless runs but has not been built yet.

## 3. Method

**Robot and physics.** The robot is the ARC-RL Leaper, a 12-joint quadruped [2] simulated in MuJoCo [1] with a 50 ms control step. The stock model weighs 0.22 kg with 150 N·m motors, so a 40 % load changes its energy use by under 0.1 %. We scale the same model to 15 kg with 80 N·m motors and carry the load as a box on the torso, chosen from a sweep of 10 to 18 kg and 60 to 150 N·m as a setting where the unloaded trot is healthy and the load effect is gradual. A fall is the simulator's own rule: the torso leaves 0.2 to 1.0 m above the ground directly under it.

**Data pipeline.** Each walk is one `WalkRecord` row: site, tile, heading, load, walker settings, seed, fall flag, duration, distance, speed, energy and cost of transport. Two experiments fill the table today: 45 walks on a flat floor (3 gait presets × 3 loads × 5 seeds) and 1,440 walks on generated terrain tiles (4 slopes × 3 bump heights × 8 headings × 3 loads × 5 seeds, up to 20 s each). The 1,440 walks take 135 s on four cores. Real terrain comes from the USGS 3DEP 1 m elevation model [3]. A window is cut, refined to 5 cm cells (about a ninth of the 0.45 m leg) and placed under the robot as a heightfield.

**Walkers (baseline and proposed).** The baseline is the stock trot: an open-loop central pattern generator [4] with one fixed setting. Two additions were built after watching it fail. Every fall on real terrain was a backward flip, so a *balance reflex* shortens the front legs as the nose rises. The stock trot also stalls on climbs of 6 to 8°, so a *terrain-aware trot* reads the slope 1.5 m ahead and switches between five settings, one per slope band, each found by a CMA-ES search [5] on generated slopes at 0 and 40 % load.

**Routes (baseline and proposed).** Until the learned planner lands, a stand-in plans on 2 m cells with Dijkstra's algorithm. The baseline minimises length. The proposed route minimises length + λ × (−ln(1 − p)), where p is the fall chance of a cell. Today p comes from an illustrative slope curve, not from data; replacing it with the learned fall model is the next step.

**Experiment on real terrain.** Job A crosses the Quincy quarry walls: 360 m by the shortest route and 393 m by the least-cost route. Each of 2 routes × 3 walkers is run at 0, 20 and 40 % load with 3 seeds (54 runs). After a fall, or 20 s without progress (a stall), the robot is stood up 1 m further along the route, as an operator would. Metrics: time to goal, falls, stalls, and the share of the route walked unaided.

## 4. Preliminary results

![What the walk table holds: 1,485 walks; falls rise with slope, uphill heading, bump height and load.](../figures/slot23_dataset.png){.half}

**Load and terrain (generated tiles).** On a flat floor, a 40 % load slows the medium trot from 0.605 to 0.472 m/s (−22 %) and raises energy per meter from 676 to 853 J/m (+26 %), with no falls in 45 walks. On the generated tiles, falls rise from 9.8 % of walks with no load to 24.2 % at 40 % load. Heading matters as much as load: on a 6° slope, 96 % of straight-uphill walks fall and none of the downhill ones do (Figure 2). This is why the planner's state is (tile, heading) and not the tile alone.

![Job A at Quincy Quarries: two routes × three walkers, 9 runs per bar.](../figures/jobA_routes.png)

| Route | Walker | Time to goal | Falls | Stalls | Walked unaided |
|---|---|---|---|---|---|
| shortest (360 m) | stock trot (baseline) | 33.2 min | 32.3 | 30.7 | 65 % |
| shortest | terrain-aware | 16.1 min | 10.4 | 19.0 | 84 % |
| least cost (393 m) | stock trot | 30.1 min | 5.8 | 7.9 | 91 % |
| least cost | balance reflex | 31.3 min | 0.9 | 16.8 | 89 % |
| least cost | terrain-aware (proposed) | 12.6 min | 1.2 | 3.4 | 97 % |

**Real terrain (job A).** The least-cost route is better than the shortest on every metric with every walker, although it is 9 % longer. Changing only the route cuts falls by 82 % (32.3 to 5.8). Changing only the walker halves the time. Both together take the baseline's 33.2 minutes and 32.3 falls to 12.6 minutes and 1.2 falls. The balance reflex shows a trade-off: it removes most falls but turns them into stalls on climbs, so it is slower than the stock trot.

**Failure cases and limits.** One site and one job. The route planner and its fall curve are stand-ins. The gait settings were tuned on generated slopes, not on Quincy. The 1 m lidar smooths out rocks smaller than about a meter, so real ground is rougher than the simulated ground. The scaled robot is slow on rough ground: the stock trot averages about 0.2 m/s along job A. Results differ slightly between macOS and Linux because contact physics is not bit-identical, so each number is quoted with its run folder (`20261113_232406_job_routes` for the table above).

## 5. Lessons learned and remaining risks

- **Check that the model can answer the question.** The stock robot was too light for a payload to matter. Finding this early, by measuring before building, saved the later stages from learning on noise.
- **Watch the failures before designing the fix.** Videos of every fall showed one failure mode (backward flips), which led to a small reflex on the front legs. Levelling the whole body in roll and pitch, which we also tried, gave no gain.
- **Stand-ins keep the pipeline moving, if they are labelled.** A marked stand-in planner let the walking and evaluation code be built and tested before the real planner exists. The risk is that a stand-in result is read as final, so every figure carries its status.
- **Reproducibility is cheaper early.** The first job A table came from a local script. Turning it into an experiment file made every number traceable to a command and a code version.

| Risk | Effect | Mitigation |
|---|---|---|
| Real terrain tiles for more sites arrive late | No held-out site, weaker generalisation claim | Fall back to a second, untouched window of the Quincy tile as the held-out area |
| The learned walker does not beat the terrain-aware trot | No gain from learning on the walker side | Report it as a result; the tuned trot remains the proposed walker |
| The fall model is poorly calibrated on unseen ground | Routes and costs are wrong where it matters | Calibration check per site; terrain unlike the training data is refused, never priced |
| Prices are uncertain | The robot-versus-drone map moves | Every price gets a source; report a sensitivity range, not one number |
| Simulation results are over-trusted | Unsafe real-world use | Every output is labelled simulation only; no claim about real hardware |

**Next steps, in order:** logistic fall model on the walk table; real tiles for three to four sites; SAC walker and payload fine-tune; A* planner with the learned risk; cost per job against a drone; held-out site evaluation with 95 % intervals.

## References

1. E. Todorov, T. Erez, Y. Tassa. MuJoCo: A physics engine for model-based control. IROS, 2012.
2. ARC-RL (Leaper robot model, environments and trot controller). GitHub repository CarloRomeo427/ARC_RL, commit `abca8c8`.
3. U.S. Geological Survey. 3D Elevation Program, 1 m digital elevation model, tile `USGS_1M_19_x33y468_MA_CentralEastern_2021_B21`.
4. A. J. Ijspeert. Central pattern generators for locomotion control in animals and robots: a review. Neural Networks 21(4), 2008.
5. N. Hansen, A. Ostermeier. Completely derandomized self-adaptation in evolution strategies. Evolutionary Computation 9(2), 2001.
6. T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. Soft actor-critic: off-policy maximum entropy deep reinforcement learning with a stochastic actor. ICML, 2018.
7. P. Hart, N. Nilsson, B. Raphael. A formal basis for the heuristic determination of minimum cost paths. IEEE Transactions on Systems Science and Cybernetics 4(2), 1968.
