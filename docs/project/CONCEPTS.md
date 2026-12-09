# Core concepts

The ideas a reader needs to understand PACE, one stage at a time. Each row says what the idea
is in plain words, why PACE needs it, where it lives in the code, and which deck slides
explain it. The same "Concept:" text sits in each module's docstring and in the master deck's
speaker notes, so the code, the docs and the slides explain each idea the same way.
Everything is **simulation only**. Numbers are labelled like the deck (PRELIMINARY, ILLUSTRATIVE).

**The question.** Can a legged robot carrying a load cross real rough ground at a lower cost
in dollars, and with fewer falls, when it picks its route by risk instead of distance? And
when is it cheaper than a drone?

## Build

| Concept | In plain words | Why PACE needs it | Code | Slides |
|---|---|---|---|---|
| MuJoCo physics model | Simulates joints, motors, contacts and gravity; we control every 50 ms | Every walk, fall and energy number comes from it | `sim/env.py`, `sim/episode.py` | 16 |
| ARC-RL Leaper → `leaper_phys` | 12-joint quadruped. Stock weighs 0.22 kg, so a load does nothing; `leaper_phys` is 15 kg with 80 N·m motors and a boxed payload | Makes the payload question answerable: 40 % load = −22 % speed, +26 % J/m (PRELIMINARY) | `sim/model.py` (`PhysScale`), `sim/leaper.py` | 17, 19, 22 |
| Lidar → heightfield | USGS 3DEP 1 m lidar is a height grid; refined to 5 cm cells it becomes MuJoCo's floor | Real ground is what makes routes differ. 1 m lidar smooths rocks under ~1 m | `sim/heightfield.py`, `terrain/lidar.py`, `terrain/site.py` | 18 |
| Tiles and features | 2 m tiles with slope, roughness, step height | Inputs to the fall model and the planner | `terrain/features.py` | 33 |

## Adapt

| Concept | In plain words | Why PACE needs it | Code | Slides |
|---|---|---|---|---|
| CPG trot (Ijspeert 2008) | Coupled oscillators make a rhythmic trot; senses nothing (open-loop) | The baseline walker everything is judged against | `sim/walkers.py` | 28 |
| CMA-ES | Black-box search: sample settings, keep the best, shift, repeat | A fair tuned baseline between the stock trot and SAC | `play.py` (`GAIT_BANDS`), `gait/search.py` | 28 |
| Terrain-adaptive gait (gain scheduling) | Five trot settings, one per slope band (edges ±2°, ±7°), picked from the slope 1.5 m ahead, switched after 0.5 s | Biggest win so far: job A least-cost time 30.2 → 12.3 min (PRELIMINARY) | `play.py` (`TerrainGait`) | 28 |
| Balance reflex | Feedback rule: as the nose rises, shorten the front legs | Every fall seen was a backflip. Falls 5.8 → 0.3 but stalls 8 → 17: a trade-off | `play.py` (`balance_offsets`) | 46 |
| Capture point (Pratt 2006; Englsberger 2011) | Treat the robot as an inverted pendulum: the point COM + velocity / ω, ω = √(g / height), is where a foot must land to stop. Its distance inside the box the four feet span is a live balance margin | One number that shows balance on screen and drops before a fall; candidate input and reward term for a balance-aware walker | `sim/balance.py`, `sim/look.py`, `film.py` | — |
| Balance stress test | Shoves, noisy sensors, control lag, weak motors, slippery ground and a shifted load, each at rising strength, on flat ground | Finds where today's walker breaks before training a sturdier one | `sim/stress.py`, `pace stress` | — |
| SAC policy conditioned on payload | Soft Actor-Critic learns by trial and error (reward + entropy bonus); payload is an input | The learned side of baseline vs learned | ARC-RL `main.py`, `train/finetune.py` | 24–27 |
| 90 % stop rule | Fine-tune stops when loaded reward reaches 90 % of unloaded | Bounds compute; defines "good enough" | `train/finetune.py` | 27 |

## Learn

| Concept | In plain words | Why PACE needs it | Code | Slides |
|---|---|---|---|---|
| Walk table | One `WalkRecord` row per walk, Parquet + DuckDB | The dataset (1,440 terrain walks so far) | `core/types.py`, `sim/rollout.py`, `data/store.py` | 13, 23 |
| Semantic layer | Each metric defined once in YAML | Fall or energy is never computed two ways | `configs/metrics.yaml`, `data/semantic.py` | 13 |
| Fall-risk model | P(fall) for (tile, heading, load, walker): logistic, then boosted trees, calibrated | Turns walks into a risk map; cost multiplies by it, so calibration matters | `models/fall.py` | 34–37 |
| Leave-one-site-out | Train on all sites but one, test on that one | Shows the model works on unseen ground (no leakage) | `models/fall.py` | 37 |
| Terrain classes | k-means groups tiles; DBSCAN flags "unknown" | Unknown ground is refused, never priced | `models/`, `terrain/` | 33, 39 |

## Optimize

| Concept | In plain words | Why PACE needs it | Code | Slides |
|---|---|---|---|---|
| Cost map | Each tile costs length + λ·(−ln(1 − p)); summed, −ln(1 − p) is −ln P(no fall) | One weight λ trades meters against risk | `play.py` (`grid_routes`, stand-in) | 43 |
| Shortest vs least-cost (A*) | A* with a heuristic that never overestimates stays optimal; state = (tile, 8 headings) | The core comparison | `planner/astar.py` | 42, 44 |
| Risk-aware planning | Choose by expected cost including failure, not length | The "risk-aware" in PACE; value iteration on the full MDP checks A* | `planner/` | 45, 47 |
| Cost in dollars vs drones | trips × (hours × ($robot + $operator) + kWh × $/kWh) + P(fall) × C_fall | The business answer; every price needs a source | `cost/job.py`, `configs/prices.yaml` | 52–57 |

## Test

| Concept | In plain words | Why PACE needs it | Code | Slides |
|---|---|---|---|---|
| Metrics | Time to goal, falls, stalls, % walked unaided, J/m, CoT, $ per job | The rubric asks for defined metrics on baseline and method | `configs/metrics.yaml` | 20, 36 |
| Fall | Torso leaves 0.2–1.0 m above the ground under it | One definition everywhere | `sim/episode.py`, `sim/env.py` | 20 |
| Held-out site, 95 % intervals | One site read only at the end; intervals over seeds | Turns PRELIMINARY into VERIFIED | `eval/run.py`, `configs/sites.yaml` | 61–66 |
| Safety guards | Keep-outs, load limit, unknown tiles refused | Safety is a constraint, not a price; also the ethics mitigation | `safety/guards.py` | 58–60 |
| Chaos events and dynamic avoidance (Fox, Burgard and Thrun 1997, dynamic window) | Obstacles turn up during a trip: boulders and crates pop up on the route, rocks, people and carts cross it. A 360° lidar sees them, a tracker estimates how each one moves, and every 0.1 s the robot tries every turn/speed command for 3 s against where the obstacles will be and picks the cheapest: meters to go + the route planner's slope price + the price of a hit × e^(−clearance/σ) | A planned route is only right for the world as mapped. The hit price grows with robot + load mass (impact energy), so a heavier robot keeps a wider safety bubble: the payload-aware part. Dodges turn and slow only: sidesteps tripped the 110 kg walker | `sim/chaos.py`, `chaos.py`, `pace chaos` | — |
| Ground chaos: slip and sink (Coulomb, Bekker 1969, Janosi-Hanamoto 1961) | Each foot gets the ground it stands on: ice, wet rock, moss, grass, mud, clay, sand, snow, gravel, loose rock, puddles. Friction is drawn per step; soft ground sinks by Bekker's pressure law under the real foot force and does not spring back; soil only grips once the foot has slid a few cm (Janosi); mud, sand, water and grass drag the leg; stones roll under a foot. A slip reflex slows the walk while the feet slip | A route can be the right shape and still be ice or mud underfoot. The load matters twice: a heavier robot sinks deeper and needs more grip. The reflex cut falls by a third at 110 kg; training on random ground alone did not | `sim/ground.py`, `ground.py`, `pace ground` | — |
| Ground adaptation module (RMA, Kumar 2021) | A small network reads the robot's own last second of joint and body sensing and estimates the grip and sinkage under each foot; the reflex slows on ground it judges slippery or soft before the feet slide | A real robot cannot see friction. Sinkage reads well from its own sensing, grip only roughly. At 110 kg it cut falls 30 → 27 % (edges 41 → 30 %); a walker retrained even with the true ground facts fell more | `train/adapt.py`, `pace ground-adapt`, `pace ground --adapt` | — |
| Terrain-aware walking | Walk each ground alone to learn what it costs (time + fall risk per meter); a camera classifier names the ground ahead; a grid planner routes around costly ground using a prior scan, the live camera and what the feet feel | Avoiding bad ground beats crossing it carefully: with a prior scan, falls per crossing 3.05 → 1.05 at 110 kg, faster and cheaper; a 4 m live view alone was not enough | `ground_nav.py`, `pace ground-nav` | — |

## Results so far (simulation only, PRELIMINARY)

Quincy Quarries job A, `leaper_phys`, payload 0 / 20 / 40 % × 3 seeds = **9 runs per row**
(54 runs: 2 routes × 3 trots × 3 loads × 3 seeds). Stand-in planner and ILLUSTRATIVE fall
curve. Full table: [STATUS.md](STATUS.md#real-terrain-quincy-job-a-simulation-only-preliminary).

| Route | Trot | Time to goal | Falls | Walked unaided |
|---|---|---|---|---|
| least cost | stock | 30.2 min | 5.8 | 91 % |
| least cost | terrain-aware | 12.3 min | 1.0 | 98 % |
| shortest | stock | 33.2 min | 32.0 | 65 % |
| shortest | terrain-aware | 15.7 min | 11.0 | 85 % |

## Research question and hypotheses (PROPOSED, to agree)

> For a payload-carrying legged robot on real lidar terrain, does risk-aware route planning
> with an adaptive or learned gait lower cost per job and falls compared with shortest-path
> routing and a fixed gait, and when is it cheaper than a drone?

- **H1** Least-cost routes at least halve falls vs shortest, for under 15 % extra distance.
- **H2** Adaptive and learned walkers beat the fixed CPG on time and falls, more so with load.
- **H3** A calibrated fall model scores close on a held-out site to its in-site score.
- **H4** There is a load and distance region where the robot is cheaper than a drone.

**Baseline → proposed ladder.** Walkers: stock CPG → CMA-ES / terrain-aware CPG → SAC with
payload. Planners: shortest → slope cut-off → Dijkstra → A* with learned risk. Risk: ILLUSTRATIVE
slope curve → logistic → boosted trees.

## How knowledge flows

1. A new idea gets a row here first (what, why, code, slides).
2. Its module docstring gets a matching `Concept:` paragraph pointing back here.
3. The master deck slide that explains it gets the same text in its speaker notes
   (block `CONCEPT · CODE · STATUS`).
4. Its numbers go in [STATUS.md](STATUS.md) with their run folder; this page only copies the
   headline.
5. The handoff in [../ai/handoffs/](../ai/handoffs/) names any concept that changed.
