# Handoff: the simulation segment, for the presentation (Jay → Henry)

Henry presents the simulation part of PACE in 3–4 slides. This file is for Henry and his
assistant: it explains what we simulated, on what machine, how the simulated robot and its
motors work, how the simulation changed over time, which graphs to show, and what the
simulation cannot tell us. Models (fall, effort, planner) and the research papers are Jay's
part of the talk and are left out on purpose.

**Every number here is simulation only. The heavy-lift robot is hypothetical.** Keep those two
labels on every slide and figure. Numbers carry the status labels from `AGENTS.md`
(PRELIMINARY, ESTIMATE, ASSUMPTION, HYPOTHETICAL). Full tables and run folders are in
[`docs/project/STATUS.md`](../../project/STATUS.md); this file points to the sections.

---

## 1. Summary in three sentences

We simulate a four-legged robot in MuJoCo walking over real lidar terrain from Quincy Quarries
while carrying a load, and measure falls, stalls, time and battery energy. The simulated robot
grew from the course's 0.22 kg ARC-RL Leaper, through the 12.7 kg Unitree Go1, to a hypothetical
85.5 kg heavy carrier with real motor limits and a motor heat model. With the accurate contact
solver and a lidar-aware walker, it finishes 97 % of trips on a 393 m quarry route with 110 kg
(cooled knees), against 39 % without the lidar scan.

## 2. Where it ran

| Item | Value |
|---|---|
| Main machine | Jay's MacBook Pro, Apple M5 Pro, 18 CPU cores, 24 GB RAM, macOS 26.6 |
| Accelerator | None: all simulation and training on CPU (no GPU) |
| Physics engine | MuJoCo 3.17.0 (Python bindings) |
| Learning stack | PyTorch 2.15.0, rsl_rl PPO (Go1 family), ARC-RL SAC (Leaper) |
| Python / tooling | Python 3.12, `uv` (exact versions in `uv.lock`) |
| Parallelism | 13–14 worker processes (`pace.parallel.map_jobs`, spawn), a 12 GB memory guard |
| Second machine | A Linux x86-64 cloud container for the reproducible job A batch (run `20261113_232406_job_routes`) |

Typical costs on the Mac: a Go1 PPO fine-tune of 2,000–3,000 iterations takes 8–16 min; one
393 m job A walk takes about 5.5 s; the 21,600-walk terrain energy study took 14 min on 13 cores.
Contact physics differs slightly between the Mac and Linux, so the same batch gives slightly
different numbers on each (STATUS, "Real terrain: Quincy job A").

## 3. What is simulated

- **Physics.** MuJoCo rigid-body simulation, 4 ms physics step (`SIM_DT`), 20 ms control step
  (`CTRL_DT`, 50 Hz): every 0.02 s the walker sends 12 joint targets and MuJoCo runs 5 physics
  steps. Joints are position-controlled (a PD loop, `KP` 35 and `KD` 0.5 at Go1 size, scaled with the robot).
- **Contact solver.** MuJoCo's default effort: 100 Newton iterations, 50 line-search iterations
  (`SOLVER_ITERATIONS`). See §5: the 1-iteration setting we inherited made the robot fall too often.
- **Terrain.** Real ground: USGS 3DEP 1 m bare-earth lidar of Quincy Quarries (2021), a 600 m window,
  turned into MuJoCo height fields. Patches are 20–30 m squares refined to a 5 cm grid; the job A
  corridor is about 380 m at 25 cm. 1 m lidar cannot see rocks smaller than about a metre, so we
  scatter made-up rock clusters (up to 15–20 cm) to test that.
- **Load.** Extra mass in boxes on the trunk: side packs ("panniers", default), a top box, a belly
  pod, or a belly pod on a motor-held gimbal. Load shifts the centre of mass and adds torque on
  every joint.
- **Sensors.** Body readings (gravity direction, spin, joint angles and speeds) with realistic
  noise, and for the newest walker a lidar height scan: 35 ground heights on a 7 × 5 grid from
  0.75 m behind to 1.5 m ahead, 10 Hz, with 3 cm noise, a ±5 cm bias, 5 % dropped points and
  dropped chunks.
- **Job A.** The test job: carry the load 360–406 m across the quarry (start and goal in
  `configs/sites.yaml`). A fall is a body tilt past about 70°; a stall is 20 s without progress.
  After either, the robot is stood up 1 m further on and the event is counted.

## 4. The robots, step by step

| Robot (`--robot`) | Mass | Joint motors | Why we moved on |
|---|---|---|---|
| ARC-RL Leaper (stock) | 0.22 kg | 150 N·m (course model) | Load barely changes it; absolute energy is meaningless |
| `leaper_phys` | 15 kg | 80 N·m | Carried only a few kg; stalls on 6–8° climbs |
| Unitree Go1 (MuJoCo Menagerie) | 12.7 kg | 23.7 / 35.6 N·m | Good walker, but motors limit it to about half its weight on rough ground |
| `go1_go2knee` | 12.7 kg | Go2 knee, 45.4 N·m | Small gain |
| `go1_xl` (1.6×, HYPOTHETICAL) | 52 kg | knee 233 N·m | Showed size helps; no real motor behind it |
| **`go1_hl` heavy carrier (1.886×, HYPOTHETICAL)** | **85.5 kg** | **MyActuator RMD-X15-450 class: 450 N·m peak, 145 N·m continuous** | Current robot |
| `go1_hl_cool` (what-if) | 85.5 kg | same, 174 N·m continuous (better cooling, +20 %) | Shows the effect of motor cooling |

**How the heavy carrier was built.** The Go1 is scaled by dynamic similarity (`scale_spec`):
lengths × s, masses × s³, inertias × s⁵, joint torques and stiffness × s⁴. The scale s = 1.886
was chosen so the knee's peak torque equals the strongest electric joint actuator we found, the
MyActuator RMD-X15-450 (reseller listings: 450 N·m peak, 145 N·m rated, 3.5 kg, 72 V). The
nearest real robot in size is the Unitree B2 (60 kg). It is not a real product: say "hypothetical,
B2-class" on the slides.

## 5. Simulation updates that changed the results

In order, with what each did. These make a good "what we fixed" slide.

1. **Payload layouts and size-independent rewards** (`58be28d`). Loads can hang as side packs; the
   reward's torque and energy penalties are divided out by size, so a scaled robot is judged like a Go1.
2. **Motor heat model** (`d2ba4f8`). See §6. Before it, the robot could use peak torque forever.
3. **Real repeats** (`7c62f80`). Route runs were deterministic, so "3 seeds" were one run three
   times. Sensor noise is now drawn from each seed; older "3 seeds" tables were corrected in STATUS.
4. **Fall rule in training** (`c437e1c`). Training episodes now end at the same 70° tilt that
   route runs count as a fall, so near-falls cost the walker something.
5. **Contact-solver fix** (`db37e22`), the biggest one. The Go1 scenes came from a GPU setup that
   runs the contact solver for 1 iteration per step. For a 160 kg robot-plus-load that is not
   accurate. At 75 kg with cooled knees, 1 iteration gave 91/100 clean trips, 100 iterations gave
   99/100 (196/200 in a longer check). Every result before this fix had fall rates that were too high;
   STATUS marks them.
6. **Accurate-physics retrain and pods** (`f8068ea`). Retrained under the accurate solver; tested a
   belly pod and a gyro-stabilised pod. Holding the load level made no measurable difference: falls
   come from the legs giving way, not from load sway.
7. **Lidar height scan and rock clusters** (`401c095`). The walker sees the ground ahead (§3). Its
   network was widened from 48 to 83 inputs with the new weights at zero, so it starts as the blind
   walker and learns to use the scan.
8. **Battery power model** (`8472495`). Battery watts per joint from the motor datasheet (§6),
   replacing the old "joint energy ÷ 0.5" estimate.

## 6. Motors, power and heat (and why no hydraulics)

**Electric joints only.** Every joint is an electric motor with a planetary gearbox, like the
MyActuator X15, Unitree, ANYmal and Spot robots. We did not model hydraulics.

**Why not hydraulics (for questions).** Hydraulic legged robots exist for heavy loads (Boston
Dynamics' BigDog, IIT's HyQ; also the earlier hydraulic Atlas humanoid). Hydraulics give high force for their weight
and absorb impacts well, but need a pump and an engine or large battery running all the time,
hoses that can leak, and are loud and hard to maintain. Electric actuators are now strong enough
for B2-class robots and are simpler, quieter and more efficient at low speed, which is why current
commercial quadrupeds are electric. Our result that heat in the motors sets the load limit is the
electric version of this trade-off. No hydraulic numbers are in our work; keep it qualitative.

**How battery power is computed** (per joint, every 0.02 s, `data/interim/cost/scripts/power_model.py`):

| Part | Formula | Values |
|---|---|---|
| Mechanical work | τ · ω (driving only) | from the simulator |
| Gearbox loss | work × (1/η_gear − 1) | η_gear 0.90 (ASSUMPTION) |
| Motor winding (copper) heat | 3 · R · (τ / Kt)² | Kt 5.8 N·m/A, R 0.08 Ω (ESTIMATE, X15 datasheet copies) |
| Driver loss | (work/η_gear + heat) × (1/η_drv − 1) | η_drv 0.95 (ASSUMPTION) |
| Computer + lidar | constant | 150 W (ASSUMPTION) |

Braking joints (τ·ω < 0) give nothing back by default; with regeneration, 6–8 % would come back.

**Results at 0.8 m/s on Quincy patches** (21,600 walks, PRELIMINARY, ESTIMATE model):

| Load | Battery power | Energy per km | Winding heat share |
|---|---|---|---|
| 0 kg | 1.71 kW | 807 Wh | 20 % (337 W) |
| 60 kg | 1.78 kW | 718 Wh | 37 % (669 W) |
| 90 kg | 2.01 kW | 816 Wh | 44 % (892 W) |

- Winding heat grows with torque squared, and holding a load needs torque even when standing,
  so heat is the part that tracks load.
- Faster is cheaper per km (60 kg: 953 Wh/km at 0.43 m/s, 648 at 0.95 m/s): fixed costs
  (electronics, holding the load) are spread over more metres.
- Terrain at 60 kg: a 20 % climb costs about 40 % more per km than level ground (about 2.5 times
  the physics minimum for lifting); rough ground +16 %; hidden 20 cm rocks +6 %.

**Motor heat limit** (`Go1Env`, `thermal_tau_s` 30 s, ASSUMPTION). Each joint tracks a 30-second
running average of torque². When its square root passes the continuous rating (145 N·m, or 174
with cooled knees), the joint is held to that rating until it cools to 90 % of it. Peak torque
(450 N·m) is for bursts only. On job A the hottest knee reaches its rating from about 55 kg on
today's motors (about 90 kg cooled) and stays held there; past that, falls climb quickly.

**Load limits, accurate physics, job A, 0.8 m/s** (PRELIMINARY, 100–200 trips per load):

| Robot / walker | Practical limit | Detail |
|---|---|---|
| Today's motors, blind walker | about 60 kg | 98 % clean at 60 kg, 63 % at 75 kg, 0 % at 90 kg |
| Cooled knees, blind walker | about 85 kg | 97.5 % at 85 kg, 71 % at 100 kg, 1 % at 110 kg |
| Cooled knees, lidar walker | about 110 kg | 99.3 % at 90 and 100 kg, 97.3 % at 110 kg (blind: 39 %) |

## 7. Graphs to use (3–4 slides)

Committed figures are in `reports/figures/`. The rest are local outputs in `data/interim/`
(gitignored; Jay shares them on the team Drive).

| Slide | Message | Figure(s) |
|---|---|---|
| 1. Setup | Real quarry ground, a robot that grew to carry real loads, all on one laptop CPU | `reports/figures/pipeline.png`, `data/interim/cost/payload_showcase.png`, a job A video (`data/interim/cost/jobA_hl110_lidar_small.mp4`) |
| 2. Fixing the simulation | The 1-iteration solver inflated falls; motor heat sets the load limit | `data/interim/cost/physics_fix.png`, `data/interim/cost/load_limit.png` |
| 3. Seeing the ground | The lidar scan holds 110 kg at 97 % clean vs 39 % blind | `data/interim/cost/lidar_vs_blind.png` |
| 4. Energy and limits | 1.7–2.0 kW; winding heat grows with load; hills and roughness cost more | `data/interim/cost/patch_energy/figures/e1_power_breakdown.png`, `e2_energy_vs_terrain.png` |

Earlier, smaller-robot figures if a back-up slide is needed: `reports/figures/slide22_load_effect.png`
(Leaper load effect), `reports/figures/jobA_routes.png` (Leaper gaits on job A),
`reports/figures/slot23_dataset.png` (walk table contents).

## 8. Practical limitations (say these out loud)

- **Simulation only, hypothetical robot.** No real robot has been run. The heavy carrier is a
  scaled Go1 with a motor class that exists, but the combined robot does not.
- **Absolute energy is high.** Our walker draws 3–4× what Spot (about 376 W), ANYmal D
  (466–622 W) or a Unitree B2 carrying 20 kg (≤ 560 W) average from their batteries (battery ÷
  runtime, spec sheets). The walker is a scaled Go1 policy never tuned for efficiency, and the
  references include idle time. Compare loads, terrains and routes, not totals.
- **Motor and power models are estimates.** Kt and R come from reseller copies of the X15
  datasheet; gearbox and driver efficiencies, the 150 W base load and the 30 s thermal time
  constant are assumptions. "Cooled knees" (174 N·m continuous) is a what-if, not a sourced part.
- **Contact physics.** Results depend on solver settings (§5, item 5) and differ slightly between
  machines. Feet slipping, soft soil, mud, water, vegetation and loose rock are not modelled; the
  ground is rigid.
- **Terrain resolution.** 1 m lidar smooths out anything under about a metre; small rocks are
  made up. Only one site (Quincy) so far; the held-out test site is read once at the end.
- **No hydraulics, no battery limits in the run.** The robot never runs out of battery in a
  walk; range is computed afterwards (a B2-class 2.25 kWh battery gives about 2.4–2.6 km loaded
  from our energy, about 7 km if calibrated to B2's published range, ESTIMATE).
- **Stand-ups are free in the sim.** After a fall the robot is placed upright; in reality that
  needs an operator (priced at 5 minutes each in the cost model, ASSUMPTION) and may damage it.
- **One walker, one job.** Results are for job A and one training run per walker; seeds vary
  noticeably (STATUS, SAC and Go1 sections).

## 9. How to reproduce (for Henry's assistant)

```bash
uv sync --all-extras && uv run pace doctor                      # setup, ends with "All good."
uv run pace play --robot leaper_phys --terrain quincy           # look at the Quincy ground (opens a window)
uv run pace run configs/experiments/job_routes.yaml workers=4   # Leaper job A batch (~8 min)
uv run pace report routes                                       # -> reports/figures/jobA_routes.png
# Heavy carrier: training configs (each a run folder under runs/)
uv run pace run configs/experiments/go1_hl_cool_lidar.yaml      # lidar walker, ~16 min on 14 cores
```

- Walk one job A trip with power logging (Python): `pace.play.follow_route_go1("A", "least_cost",
  load_frac, seed, "runs/20261116_001412_go1_finetune/go1_lidar_best.pt", robot="go1_hl",
  payload_layout="panniers", robot_kwargs={"motor_rated_nm": 174.0, "height_scan": True},
  on_step=PowerLogger())` with `PowerLogger` from `data/interim/cost/scripts/power_model.py`.
- Energy study: `data/interim/cost/scripts/patch_energy.py`, then `effort_figures.py` for the graphs.
- Trained walkers live in `runs/` (gitignored). The ones that matter: `runs/20261116_001412_go1_finetune/go1_lidar_best.pt`
  (lidar) and `runs/20261115_221007_go1_finetune/go1_best_it2000.pt` (blind); Jay shares them on the Drive.
- macOS: video needs `MUJOCO_GL=glfw`, headless runs `MUJOCO_GL=disable`; `pace play` relaunches
  under `mjpython`.

## 10. Gotchas

- Fall rates in STATUS sections above "Contact-solver fix" are too high (1-iteration solver);
  quote only numbers from that section on.
- "3 seeds" in the early heavy-lift tables were one run each; the correction is in STATUS.
- The Go1 terrain grid is 5 cm on training patches but 25 cm on the job A corridor.
- A second MuJoCo renderer in one process draws garbage on macOS; reuse one renderer for videos.
