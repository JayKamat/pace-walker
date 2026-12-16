# Status

Where the project stands, with the runs behind each number. Simulation only throughout.
Update this file in the same PR as the work it describes. Plan: [ROADMAP.md](ROADMAP.md).

**Final submission:** the report [reports/final/final_report.pdf](../../reports/final/final_report.pdf)
and the main [README](../../README.md) summarize the headline numbers below; the sections
further down hold every run folder and reading. Shipped walkers: [runs/README.md](../../runs/README.md).

Runs below: Jay's MacBook (Apple Silicon), macOS, Python 3.12.14, MuJoCo 3.17.0,
gymnasium 1.4.0, torch 2.15.0, ARC-RL `abca8c8`, 29 Oct 2026.

## What works today

| Item | Result | Time |
|---|---|---|
| Setup: `uv sync --all-extras`, `pace doctor` | All good | < 1 min after downloads |
| Stock trot, 3 presets × 0/20/40 % load × 5 seeds (`pace gait-check`) | 45 runs, 0 falls | ≈ 9 s |
| Videos following the robot (`--video`) | 6 clips | ≈ 21 s |
| Per-step log, 96 columns (`--log-steps`) | see [DATA_DICTIONARY.md](../engineering/DATA_DICTIONARY.md) | seconds |
| Live viewer (`pace play`) | real time, keys work, auto-reset on fall | tested on macOS only |
| Real ground in `pace play --robot leaper_phys --terrain quincy` | Quincy Quarries lidar (USGS 3DEP 1 m), 30 m patch at true size | direct tile read until `lidar.read_window` lands |
| Route following `pace play --job A --route least_cost\|shortest` | robot steers itself along a planned route on a 380 m lidar corridor | stand-in planner (preview method) until `pace.planner` lands |
| Balance reflex `--balance` (key 5) | front legs shorten as the nose rises; stops backflips | off by default |
| Terrain-aware gait `--terrain-gait` | 5 trot settings picked from the slope 1.5 m ahead | settings from CMA-ES on made-up slopes |
| Walk table (`pace walk-log` → `data/processed/walks/site=flat/`) | 45 `WalkRecord` rows | ≈ 9 s serial, 2.8 s with `--workers 4` |
| Scaled robot `--robot leaper_phys` (15 kg, 80 N·m, boxed payload) | load changes speed, energy and falls (below) | same speed as stock |
| Terrain walks (`pace walk-terrain` → `site=synth/`): heightfield under the robot, 8 headings | 1,440 `WalkRecord` rows | 157 s with 4 workers |
| Load figure (`pace report load`) | `reports/figures/slide22_load_effect.png` | seconds |
| Job A route batch as an experiment (`pace run configs/experiments/job_routes.yaml`) | 54 runs: 3 trots × 2 routes × 3 loads × 3 seeds, `results.csv` + `summary.md` in the run folder | ≈ 8 min with 4 workers |
| Dataset figure (`pace report dataset`, deck slot 23) | `reports/figures/slot23_dataset.png` | seconds |
| Route figure (`pace report routes`) and pipeline diagram (`pace report pipeline`) | `reports/figures/jobA_routes.png`, `pipeline.png` | seconds |
| Experiment YAMLs (`pace run`), run folders with config + git commit + versions | works | — |
| Wheel + sdist (`uv build`), configs bundled; works installed outside the repo | works | seconds |
| Docker image for headless Linux runs | written, **not built** (no Docker on the Mac) | — |
| ARC-RL controller CLI (`--video`, `--out`) | works | ≈ 1.4 s |
| ARC-RL `collect_dataset` (5 episodes) | works | ≈ 1.3 s |
| Hugging Face expert dataset (`leaper_cpg.hdf5`, 1000 episodes) | downloads | ≈ 13 s |
| SAC walker training in `pace.train` (`pace run configs/experiments/sac_train.yaml`, then `sac_finetune.yaml`): load in the observation, learning curve + checkpoint per seed, walker `sac:<checkpoint>` | base walker (3 seeds × 1M steps) and load fine-tune trained; numbers in "SAC walker" below | base 68 min, fine-tune 15 min, 3 seeds side by side (≈ 255 env steps a second per seed) |
| ARC-RL SAC training (`main.py`, 2 tiny epochs) + checkpoint reload | works (macOS: `DISPLAY=:0 WANDB_MODE=disabled`) | ≈ 5 s per reload + epoch |
| Bastion, Queen, Tick CPG controllers | each runs | ≈ 0.4 s |

## Stock trot on flat ground (5 seeds × 50 s each)

| Preset | Load | Falls | Speed (m/s) | Distance (m) |
|---|---|---|---|---|
| slow | 0 / 0.2 / 0.4 | 0/5 each | 0.263 / 0.290 / 0.273 | 13.1 / 14.5 / 13.7 |
| medium | 0 / 0.2 / 0.4 | 0/5 each | 0.520 / 0.607 / 0.615 | 26.0 / 30.4 / 30.7 |
| fast | 0 / 0.2 / 0.4 | 0/5 each | 0.744 / 0.689 / 0.656 | 37.2 / 34.5 / 32.8 |

From the per-step log (medium and fast, no load, seed 0):

- Torso height is steady at 0.43 m (range 0.395–0.496), far from the 0.2 m fall line.
  Roll stays within ±8°; pitch averages +3–4° (nose slightly down).
- The front feet touch the ground only ≈ 11 % of the time; the rear feet 34–43 %. All four
  feet are in the air ≈ 18 % of the time, so it is a bouncing trot, not a clean diagonal one.
- The reward favours *medium*: its 1.2 Hz clock and 0.6 m/s target match that preset.
  Medium scores 2.73 per step, fast 2.24; fast walks 18 % further but scores 18 % less.
- Motor commands never exceed 0.78 of the ±1 range.

## Payload now changes the walk (scaled robot, PRELIMINARY)

Runs in this section: Linux x86-64 cloud container, Python 3.12, MuJoCo 3.17.0, 12 Nov 2026,
run folders `20261112_025654_walk_log` and `20261112_025713_terrain_walks`. Rebuild with
`pace run configs/experiments/payload_check.yaml`, `pace run configs/experiments/terrain_walks.yaml`
and `pace report load` (figure: `reports/figures/slide22_load_effect.png`).

**The stock Leaper cannot answer the payload question.** It weighs 0.22 kg with 150 N·m
motors and heavy joints; a 40 % load changes energy by under 0.1 %. Robot `leaper_phys`
(`pace.sim.model.PhysScale`) is the same model with the body density raised so it weighs
**15 kg** and the motors limited to **80 N·m**; the load is a box on top of the torso. The
trot's gains are unchanged in N·m. ARC-RL's files are not edited. Joint armature and damping
stay at the stock values: cutting either to 0.3× or less makes the 20 Hz trot unstable
(falls on flat ground in a 108-setting sweep), so they are treated as part of the geared
motors. Mass and torque were picked from a sweep (10–18 kg × 60–150 N·m) as a setting where
the unloaded trot is healthy and the load effect is steady rather than a cliff.

Flat floor, `leaper_phys`, 5 seeds × 50 s, 0 falls in all 45 walks:

| Preset | Speed (m/s) at 0 / 20 / 40 % | Energy per meter (J/m) | CoT |
|---|---|---|---|
| medium | 0.605 / 0.546 / 0.472 (−22 %) | 676 / 744 / 853 (+26 %) | 4.60 / 4.21 / 4.14 |
| fast | 0.682 / 0.634 / 0.585 (−14 %) | 740 / 790 / 847 (+14 %) | 5.03 / 4.48 / 4.11 |
| slow | 0.095 / 0.083 / 0.066 | 3405 / 3813 / 4769 | 23.1 / 21.6 / 23.2 |

The slow preset barely moves the 15 kg robot (the stock model walked it at 0.26 m/s), so use
medium and fast. CoT falls slightly with load because energy grows more slowly than mass.

Made-up terrain tiles (`pace.sim.heightfield.synth_tile`: a tilted plane plus smooth bumps),
medium trot, 4 slopes × 3 roughness levels × 8 headings × 3 loads × 5 seeds = **1,440 walks**
of up to 20 s, logged by one command in 157 s on 4 cores:

| | 0 % load | 20 % load | 40 % load |
|---|---|---|---|
| Falls, all 1,440 walks | 9.8 % | 16.7 % | 24.2 % |
| Falls walking uphill (within 45°), slope 0° | 0 % | 4 % | 2 % |
| slope 2° | 7 % | 16 % | 36 % |
| slope 4° | 20 % | 49 % | 69 % |
| slope 6° | 71 % | 93 % | 100 % |
| Falls on 1 cm RMS bumps (all slopes, headings) | 14 % | 21 % | 35 % |
| Mean speed on 1 cm RMS bumps (m/s) | 0.44 | 0.36 | 0.25 |

Heading matters as much as load: on the 6° slope the unloaded robot falls in 87 % of
straight-uphill walks, 7–13 % across the slope and 0 % downhill. The hand-made trot is blind
and open-loop, so these are the baseline numbers the tuned and learned walkers have to beat.

**Limits.** The tiles are not real sites and are not fitted to any (real lidar tiles are
`pace.terrain`). A fall is ARC-RL's rule measured above the local ground (torso 0.2–1.0 m
above the ground under it), so climbing a hill is not counted as a fall. Heightfield cells
are 5 cm (about a ninth of the 0.45 m leg). ARC-RL's reset noise can start a foot under the
ground, which a heightfield does not push back out, so the robot is lifted clear at reset.
The stock numbers elsewhere in this file were re-checked on Linux and agree within a few
percent (medium 0.511 / 0.606 / 0.617 m/s, fast 0.739 / 0.701 / 0.677 m/s).

## Rough-terrain pilot (Oct 7 script, re-run unchanged, fast trot, 5 seeds)

| Region | Crossed | Fell | Oct 7 (crossed / fell) |
|---|---|---|---|
| flat | 5/5 | 0/5 | 5/5, 0/5 |
| rubble 2 cm | 5/5 | 0/5 | 5/5, 0/5 |
| rubble 5 cm | 4/5 | 0/5 | 3/5, 0/5 |
| rubble 8 cm | 1/5 | 2/5 | 0/5, 3/5 |
| step 5 cm | 3/5 | 2/5 | 3/5, 2/5 |
| step 8 cm | 1/5 | 3/5 | 0/5, 4/5 |
| step 12 cm | 0/5 | 4/5 | 0/5, 4/5 |
| slope 8° | 1/5 | 4/5 | 1/5, 4/5 |
| slope 15° | 0/5 | 5/5 | 0/5, 5/5 |

Also re-run: steering courses (square, zigzag, U-turn) all complete with no fall; leg loss
(fl or rl falls, fr or rr survives) and shoves (≤ 2 m/s survive, 4 m/s falls) match Oct 7.

## Real terrain: Quincy job A (simulation only, PRELIMINARY)

Job A (`configs/sites.yaml`, PROPOSED) crosses the quarry walls: shortest route 360 m, least-cost
route 393 m (+9 %), both from a stand-in planner with the preview's ILLUSTRATIVE slope-to-fall
curve. `leaper_phys`, payload 0 / 20 / 40 %, 3 seeds each (9 runs per row, means; 54 runs in all:
2 routes × 3 trots × 3 loads × 3 seeds). After a fall or a 20 s stall the robot is stood up 1 m
further along the route; "unaided" is the share of the route it actually walked.

The table reproduces from the repo with one command (about 8 min on 4 cores):
`uv run pace run configs/experiments/job_routes.yaml workers=4`, then `uv run pace report routes`
(figure: `reports/figures/jobA_routes.png`). Run folder `20261113_232406_job_routes`, Linux
x86-64 cloud container, MuJoCo 3.17.0, 13 Nov 2026.

| route | trot | time to goal | falls | stalls | unaided |
|---|---|---|---|---|---|
| least cost | stock | 30.1 min | 5.8 | 7.9 | 91 % |
| least cost | balance reflex | 31.3 min | 0.9 | 16.8 | 89 % |
| least cost | terrain-aware | 12.6 min | 1.2 | 3.4 | 97 % |
| shortest | stock | 33.2 min | 32.3 | 30.7 | 65 % |
| shortest | balance reflex | 36.1 min | 15.6 | 47.1 | 65 % |
| shortest | terrain-aware | 16.1 min | 10.4 | 19.0 | 84 % |

The same batch run earlier on a Mac from a local script gave the same picture with small
differences (for example terrain-aware least cost 12.3 min, 1.0 falls, 98 %; shortest 15.7 min,
11.0 falls, 85 %): contact physics differs slightly between the two machines.

What we learned:

- Every fall measured was a backflip (nose rises, robot rolls onto its back), mostly going
  downhill. The balance reflex stops most of them but turns them into stalls on climbs.
- The stock trot barely moves on 3 cm bumps (about 0.6 m in 30 s) and gets about 0.1 m up an
  8-11° slope. The terrain-aware settings (short quick strides, stiffer joints, forward lean,
  balance reflex on in most bands) reach 18 m and 5 m in the same tests.
- The least-cost route beats the shortest on time, falls and stalls with every trot.

**Limits.** One site, one job, a stand-in planner and fall curve, gait settings tuned on made-up
slopes (not on Quincy). 1 m lidar smooths out rocks smaller than about a meter, and the tile's
metadata gives no vertical accuracy. Outputs and scripts: `data/interim/quincy/` (local, not
committed; its README indexes every file).

## SAC walker on flat ground (PRELIMINARY, simulation only)

Robot `leaper_phys`, flat ground, ARC-RL's SAC with its default settings. Base: trained
unloaded for 1M steps (run `20261113_211543_sac_train`). Fine-tune: stages 10 → 20 → 40 % load
with the 90 % stop rule (run `20261113_222356_sac_finetune`). Last evaluation, 5 episodes of
50 s per seed and load, mean over 3 seeds. Stock trot: medium preset, 3 seeds, same reward.

| walker | load | return | speed (m/s) | fell |
|---|---|---|---|---|
| stock trot | 0 / 20 / 40 % | 2,687 / 2,575 / 2,406 | 0.61 / 0.54 / 0.46 | 0 / 0 / 0 % |
| SAC base | 0 / 20 / 40 % | 2,474 / 2,276 / 1,877 | 0.40 / 0.38 / 0.36 | 7 / 7 / 27 % |
| SAC fine-tuned | 0 / 20 / 40 % | 2,536 / 2,558 / 2,686 | 0.45 / 0.44 / 0.44 | 7 / 7 / 0 % |

- The fine-tune removes the load penalty: return and speed at 40 % load match unloaded, where
  the base walker lost about a quarter of its return and fell in 27 % of episodes.
- Seeds differ a lot. Fine-tuned speed at 40 % load is 0.58 / 0.46 / 0.28 m/s for seeds
  0 / 1 / 2; only seed 0 is faster than the stock trot at every load.
- The stop rule fired in every stage after 20,000 to 110,000 steps (220,000 steps of
  fine-tune at most, seed 2). Its reference is each seed's own base return, so a weak base
  seed has a low bar; five evaluation episodes also make the rule noisy.
- Flat ground only. Nothing here says how SAC does on slopes or on job A.

## Go1 + PPO walker on real terrain (PRELIMINARY, simulation only)

Robot `go1`: the Unitree Go1 model from MuJoCo Menagerie (12.7 kg, 23.7 / 35.6 N·m motors)
with a payload box of 0-40 % of body mass (up to 5.1 kg). Walker `go1_ppo`: MuJoCo
Playground's Go1 joystick policy (trained with PPO on GPU by Google DeepMind; flat and rough
ground, ±1 kg), converted from ONNX to PyTorch (outputs match to 3e-6). Fine-tuned on the Mac
with rsl_rl PPO: 256 robots on 14 cores, 2,000 iterations (≈ 12 M steps) in 9.5 min, on
Quincy patches (20 m, 90th-percentile slope ≤ 30°) and 25 % flat ground, payload drawn per
episode, Playground's physics randomisation.

What the pretrained policy carries (20 s at 0.8 m/s, 3 seeds): on flat ground 0-100 % load
with no falls (16.2 → 14.5 m); on a Quincy patch it fell in 2 of 3 runs even unloaded and
within 2-5 m at 40 %. Terrain is the limit; load makes it fail sooner.

Held-out Quincy patches (40 patches not used in training, 20 s at 0.8 m/s, clean sensors).
Fine-tuned = mean ± std over 4 training seeds (runs `20261114_031506`, `_032813`, `_033749`,
`_034700`, each ≈ 10 min):

| load | fell, pretrained | fell, fine-tuned | distance, pretrained | distance, fine-tuned |
|---|---|---|---|---|
| 0 % | 30 % | 10 ± 4 % | 11.0 m | 12.3 m |
| 20 % | 43 % | 12 ± 5 % | 10.2 m | 12.7 m |
| 40 % | 70 % | 19 ± 5 % | 7.3 m | 12.4 m |

The Leaper's 100-patch sweep repeated with the Go1 (same 30 m patches, 30 s east, reset after a
fall; seed-0 fine-tune): patches with no falls, Leaper stock trot 74 (unloaded only); Go1
pretrained 58 unloaded / 29 at 40 %; Go1 fine-tuned 81 / 59. Mean distance in 30 s: Leaper
4.8 m, Go1 fine-tuned 17.0 m unloaded and 15.8 m at 40 %. The result holds on the 56 patches
that overlap the training ground by less than 10 %. Steep patches (90th-percentile slope
> 25°) remain hard: 21 % fall-free for the loaded fine-tuned Go1, against 74 % on gentler ones.

Job A (stand-in planner, ILLUSTRATIVE risk; 3 loads × 3 seeds per row; Go1 steered with
turn-rate commands, same stand-up rules as the Leaper table):

| route | walker | time to goal | falls | stalls | unaided |
|---|---|---|---|---|---|
| least cost | Go1 pretrained | 7.7 min | 1.4 | 0 | 99 % |
| least cost | Go1 fine-tuned | 7.9 min | 0 | 0 | 100 % |
| shortest | Go1 pretrained | 10.5 min | 16.9 | 8.3 | 86 % |
| shortest | Go1 fine-tuned | 9.8 min | 12.7 | 6.2 | 90 % |

Route training (`go1_routes.yaml`, run `20261114_041417_go1_finetune`, 7.6 min): the seed-0
walker continued for 1,500 iterations with half the robots started at random points on job A's
two routes and steered along them, payload 0-40 %. Job A afterwards (3 loads × 3 seeds):
least-cost 8.3 min, 0.2 falls (before 7.9 min, 0); shortest 8.8 min, 14.8 falls, 1.2 stalls
(before 9.8 min, 12.7 falls, 6.2 stalls). Held-out patches unchanged within noise (25 % falls
at 40 % load, before 23 %). So route training removed most stalls on the steep shortest route
but not its falls, and is not an overall gain; one seed.

- Job A and the patch sweep use the seed-0 walker; the 12-patch evaluation during training is
  noisy (±20 points), so use the 40-patch numbers.
- The Go1 terrain grid is 5 cm on the training patches and 25 cm on the job A corridor.
- Scripts behind the tables and videos: `data/interim/gold/scripts/` (not in git).

## Go1 payload limit (PRELIMINARY, simulation only)

Standing and walking with the fine-tuned Go1 (10 s at 0.8 m/s, flat): up to its own weight
(12.7 kg) it walks normally; at 25 kg (2x) its body sags from 0.30 to 0.16 m and it falls; at
50-100 kg it cannot stand. Its joint motors (24-36 N·m) are the limit, so heavier loads need a
stronger or bigger robot, not more training.

Heavy-load fine-tune (`go1_finetune.yaml` with `loads=[0.0, 1.5]`, from the seed-0 walker,
2,000 iterations, 8.4 min, run `20261114_190225_go1_finetune`). 40 held-out Quincy patches,
20 s at 0.8 m/s, share of walks that fell, before / after: 0 % load 18 / 8 %, 50 % 25 / 10 %,
100 % 68 / 42 %, 150 % 100 / 68 %. On rough ground the Go1's practical limit is about half its
weight; at its full weight it still falls in 4 of 10 walks.

Knee upgrade (robot `go1_go2knee`: the Go2's 45.43 N·m knee motors from MuJoCo Menagerie
instead of the Go1's 35.55; same body), fine-tuned from the heavy-load walker for loads 0-200 %
(2,000 iterations, 8.2 min, run `20261114_193505_go1_finetune`). 40 held-out Quincy patches,
share fallen, stock knees / Go2 knees: 0 % 8 / 2 %, 50 % 10 / 8 %, 100 % 42 / 25 %,
150 % 68 / 62 %, 200 % 95 / 82 %. The Go2-knee walker also had 2,000 more training iterations,
so the gain is the upgrade and the extra training together. The flat-ground "cannot stand at
25 kg" result above was the earlier walker: the heavy-load walker carries 25 kg on flat ground
with stock knees; it falls from about 32 kg.

## Go1-XL: a scaled Go1 carrying 50 kg (HYPOTHETICAL robot, PRELIMINARY, simulation only)

Robot `go1_xl`: the Go1 scaled 1.6x in length by dynamic similarity (`pace.sim.go1.scale_spec`:
masses x s^3, inertias x s^5, torques and stiffness x s^4), 52.2 kg, knee 233 N·m. Not a real
product; the Unitree B2 is the nearest real size class. The Go2-knee heavy walker (run
`20261114_193505_go1_finetune`) controls it with no extra training. 40 held-out Quincy patches,
20 s at 0.8 m/s: fell 0 / 0 / 2 / 25 % with 0 / 25 / 50 / 75 kg, 15.3 / 15.0 / 14.5 / 11.4 m.
A PPO fine-tune on the XL (run `20261114_195942_go1_finetune`) made it worse (78-100 % falls)
and is not used. Job A, 3 seeds per row: least-cost 7.7 / 7.7 / 7.8 min with 0 falls at
0 / 25 / 50 kg; shortest 11.0 / 10.4 / 8.9 min with 3 / 8 / 19 falls.

Size ladder (same walker, `scale_spec` at 1.0 / 1.3 / 1.6 / 2.0 = 13 / 28 / 52 / 102 kg,
HYPOTHETICAL above 1.0; 40 held-out Quincy patches, 20 s at 0.8 m/s): share fallen at 0 / 50 /
100 / 150 % of body mass: 1.0x 2 / 2 / 25 / 62 %, 1.3x 0 / 0 / 10 / 35 %, 1.6x 0 / 0 / 5 / 35 %,
2.0x 0 / 0 / 2 / 15 %. The 2.0x robot carries its own mass (102 kg) with 2 % falls. Bigger
robots fall less at the same payload share because the terrain is not scaled (rocks are
relatively smaller); all sizes were commanded the same 0.8 m/s. Knee torque at 2.0x is
569 N·m (35.55 x 16), beyond today's production quadrupeds that we know of.

## Heavy-lift Go1 with real motor limits (HYPOTHETICAL robot, PRELIMINARY, simulation only)

Robot `go1_hl`: the Go1 scaled 1.886x (85.5 kg) so its knee needs the strongest electric joint
actuator found, MyActuator RMD-X15-450 (450 N·m peak, 145 N·m rated, 3.5 kg; reseller listings),
on every joint. Motor heat model in `Go1Env`: each joint may use peak torque, but once its running
RMS torque (30 s time constant, an assumption) passes the rated 145 N·m it is held to 145 N·m
until it cools to 90 % of that. Walker: the Go2-knee heavy walker, unchanged.

- Flat, 30 s: 50 kg walks with joint RMS up to 122 N·m (below rated); 86 kg reaches the rated
  limit; 130 kg falls.
- 40 held-out Quincy patches, 20 s: fell 0 / 0 / 0 / 2 / 5 % at 0 / 25 / 50 / 75 / 100 kg.
- Job A (3 seeds per row): least-cost 7.5 / 8.3 / 12.7 min with 0 / 0 / 48 falls at 0 / 50 / 75 kg;
  shortest 9.7 / 10.0 / 14.2 min with 4 / 17 / 56 falls. Over an 8-13 min job the motors heat up
  at 75 kg and hold to rated torque, so the practical job payload is about 50 kg.
- A gentle PPO fine-tune with the heat model (lr 1e-4, run `20261115_004941_go1_finetune`) made
  it worse (job A least-cost 50 kg: 2 falls, 75 kg: 90) and is not used.

Side packs and heavy-lift fine-tune: with the reward's torque and energy penalties made
size-independent (`58be28d`), a PPO fine-tune directly on `go1_hl` with side packs
(`payload_layout=panniers`), the heat model and loads 0-86 kg (2,000 iterations, 8.8 min, run
`20261115_020022_go1_finetune`) helps instead of hurting. Job A with side packs (3 seeds),
original walker / fine-tuned: least-cost 50 kg 8.5 min, 1 fall / 7.8 min, 0 falls; least-cost
75 kg 14.6 min, 25 falls / 11.4 min, 3 falls; shortest 75 kg 47 / 30 falls. Short 20 s tests on
held-out patches are slightly worse after (fell 5 / 8 / 30 % at 50 / 75 / 100 kg vs 2 / 2 / 8 %):
the gain is on long, heat-limited jobs. Top box with the original walker: least-cost 75 kg 48 falls.

**Correction: the "3 seeds" above are one run each.** Go1 route runs used clean sensors, a start
at rest and a deterministic policy, so every seed gave the same run. `follow_route_go1` now adds
Playground's sensor noise drawn from the seed (`noise=True`, the default), takes the forward
speed (`speed`) and lists where each fall and stall happened (`events`). With real repeats, the
fine-tuned walker with side packs on job A least-cost:

- 75 kg, 10 runs per speed: falls / stalls per run 2.9 / 45.6, 3.7 / 32.0, 4.2 / 14.6, 5.4 / 7.8,
  6.1 / 4.5 at 0.4 / 0.5 / 0.6 / 0.7 / 0.8 m/s; no run is clean, and slowing down adds stalls.
- Why: the hottest knee passes the rated 145 N·m within the first 30 m and stays held to 145 N·m
  for the whole job. The failures cluster on the climb out of the start (about 3-4 m up in the
  first 60 m, grades up to about 17 deg) and on the long descent before the goal (about 17 m down).
- Clean runs (0 falls and 0 stalls), 0.7 / 0.8 m/s: 40 kg 30/30, 30/30; 45 kg 30/30, 30/30;
  50 kg 28/30, 7/10 (0.6 m/s: 29/30); 55 kg 25/30, 8/10 (0.6 m/s: 26/30); 60 kg 6/10, 1/10;
  65 and 70 kg 0/10.
- Even at 45 kg the hottest knee runs at about 140 N·m, close to the rated 145 N·m.
- **Revised with 100 more seeds per setting (see the cost section below): 45 kg is not fall-free
  (0.7 m/s: 96 of 100 clean, 0.8 m/s: 95 of 100). The locked setting is 40 kg in side packs on
  the least-cost route at 0.7 m/s: 130 of 130 clean runs, 8.7 min each.**

## Cost per job and route choice, job A (PROTOTYPE, ESTIMATE prices, simulation only)

Prototype of the `configs/metrics.yaml` cost formula in `data/interim/cost/` (`pace.cost` and
`pace.planner` are still stubs): cost per trip = hours x (robot + operator) + kWh x price +
falls x C_fall; hours = loaded walk + empty walk back + 5 operator minutes per fall or stall.
Prices (`data/interim/cost/prices_estimate.yaml`): electricity $0.1453/kWh (EIA, US commercial,
July 2026); robot $85,900 (Unitree B2 reseller list price) over 10,000 h + 50 % upkeep
(ASSUMPTION), so $12.89/h; operator $35.53/h (O*NET robotics technicians, BLS May 2025); battery
kWh = joint energy / 0.5 (ASSUMPTION); C_fall $2,000 (ASSUMPTION, swept $500-10,000). The walk
back is simulated on the same route at 0 kg in the forward direction (ESTIMATE).

- Candidate routes: the stand-in planner's grid with 7 edge-cost settings (length, slope risk
  weights 0-1000, uphill and downhill penalties) gave 7 distinct routes, 360-562 m. The 562 m
  climb-averse route left the simulated corridor and is dropped. The route-following call now
  takes any route (`follow_route_go1(xy=...)`), logs joint energy (`energy_j`) and peak motor
  heat (`peak_rms_nm`), and takes robot what-ifs (`robot_kwargs`).
- Heavy-lift Go1, side packs, best walker, noisy seeds: shortest (360 m, 19 m of climbing) and
  risk30 (388 m) are never clean at 45 kg. The five safe routes (least-cost, risk300, risk1000,
  climb10/climb30; 393-398 m, 3.4-4.3 m climb) perform alike: clean runs fall from about 96-100 %
  at 40-45 kg to 90 % at 50-55 kg, 56-80 % at 60 kg and 0-40 % at 65 kg. Route choice removes
  the dangerous routes but does not lift the payload ceiling; motor heat does.
- Per trip at 0.7 m/s on the safe routes (pooled): time costs $13.4-14.4 and energy 7-8 cents;
  falls dominate. Expected $ per kg delivered with C_fall $2,000: 40 kg $0.59 (199 of 200
  clean), 45 kg $1.72, 50 kg $3.78, 55 kg $3.90, 60 kg $11.11. Today the cheapest and safest
  payload is 40 kg; a 90 kg job is cheaper as three 40 kg trips than as two 45 kg trips.
- What-if, HYPOTHETICAL: knee motors that hold 174 N·m continuously (+20 %, for example better
  cooling; the 450 N·m peak unchanged), least-cost route, 0.7 m/s, 120 runs each: clean 120/120
  at 50 kg, 117/120 at 60 and 70 kg, 118/120 at 75 kg, 76/100 at 80 kg. $ per kg: 50 kg $0.27,
  75 kg $0.63. +40 % (203 N·m) gives the same results up to 75 kg and is 20/20 at 80 kg. A residual 1-3 % of
  runs with one fall remains at every payload above 50 kg; it is spread along the route, not tied
  to one spot.

## Fall-focused heavy-lift walker, power, range and $ per job (PRELIMINARY, simulation only)

Training episodes used to end only when the robot was upside down, while route runs count a fall
at about 70 deg tilt, so near-falls cost the policy almost nothing. `fall_upright` (Go1Env,
`go1_finetune`) ends training episodes at the route-run tilt. Run `20261115_113954_go1_finetune`
(`configs/experiments/go1_hl_zero_fall.yaml`, 3,000 iterations, 14 min): HYPOTHETICAL `go1_hl`,
side packs, heat model, loads 26-68 kg, a fifth of the robots on job A's routes (more passed the
12 GB memory budget), start = the best heavy-lift walker. Its final walker beat its
iteration-1500 checkpoint on job A.

- Job A least-cost, 0.7 m/s, noisy seeds, 240 runs per load (old walker in brackets): clean
  (0 falls, 0 stalls) 40 kg 98.3 % (99-100 %), 45 kg 95.8 % (96 %), 50 kg 96.7 % (90 %),
  55 kg 95 % in 40 runs (89 %), 60 kg 75 % in 40 runs (56 %). No stalls at any load. Slower:
  9.6 min vs 8.7.
- Zero falls is not reached: about 2.5 % of trips at 40-50 kg have one fall, spread along the
  route. Six of them were at a 20-28 deg drop beside the goal that the 2 m planning grid does
  not see; a 0.5 m lidar re-plan of the route's band (`data/interim/cost/scripts/local_refine.py`)
  removes those (max slope under the route 22.6 -> 18.0 deg) but the overall rate stays the same
  (40 kg 98/100, 50 kg 93/100).
- Speed (40 runs each, 40 and 50 kg, 0.5-0.9 m/s): the fall rate does not change with speed, and
  faster uses less energy per trip (joint energy 508 -> 481 kJ at 40 kg) because standing under
  load costs power every second. Best: 0.8-0.9 m/s.
- Power and range (ESTIMATE, battery kWh = joint energy / 0.5): about 1.7 kW at 0.7 m/s, 2.1 kW at
  0.9 m/s; 0.70-0.74 kWh per loaded km, so 2.4-2.6 km per charge on a B2-class 2.25 kWh battery
  with 20 % reserve. Calibrated instead to the Unitree B2's published range (>15 km with 20 kg,
  1.875 Wh per km per kg): 7.1 km loaded with 50 kg. The simulator's joint energy counts braking
  work as spent, so the first figure is pessimistic.
- $ per trip at 50 kg, 0.9 m/s (prices as in the cost section, falls at the pooled 2.5 %): time
  $12.5, energy 8 cents, falls $50; $1.25 per kg delivered. With these rates 50 kg per trip is
  cheaper per kg than 40 kg ($1.56) because the fall rate is the same.

## 75 kg setup (HYPOTHETICAL robot, PRELIMINARY, simulation only)

Robot `go1_hl_cool`: `go1_hl` with joints that hold 174 N·m continuously instead of 145 N·m
(+20 %, for example better cooling; 450 N·m peak unchanged). It is already the strongest electric
joint found (RMD-X15-450), so the extra continuous torque is the what-if; no sourced part has it.
Job A least-cost, side packs, 75 kg, noisy seeds:

- Fall-focused heavy-lift walker, 0.8 m/s: 91 of 100 runs clean (0.09 falls per trip). Speed does
  not help: 0.5 / 0.6 / 0.9 m/s give 91 / 87 / 82 of 100.
- A fall-focused fine-tune on this robot (`configs/experiments/go1_hl75_zero_fall.yaml`, loads
  51-86 kg, run `20261115_141415_go1_finetune`, 13 min) did not help: checkpoints at iterations
  500-3000 were clean in 95 / 83 / 65 / 75 / 67 / 83 % of 60 runs each.
- A balance reflex (stand still once the trunk tips past a threshold) changed nothing at three
  thresholds: the falls are sudden. The trunk sinks and tips over in about 0.6 s on straight
  ground, faster than a stop can act.
- So with this walker, 75 kg is about 91-95 % fall-free per trip on job A. Getting closer to zero
  needs a different policy (longer training or training from scratch on heavy loads, more compute)
  or a robot for which 75 kg is a smaller share of its own mass.

## Contact-solver fix: most falls were a simulator shortcut (PRELIMINARY, simulation only)

The Go1 scenes came from Playground's GPU setup, which runs MuJoCo's contact solver for 1
Newton iteration per step (and only the feet touch the ground). For the heavy-lift robot with
75 kg (about 160 kg in all) that is not accurate. Job A least-cost, 75 kg, cooled knees,
fall-focused walker, 0.8 m/s, 100 runs each: 1 iteration 91 clean; 100 iterations 99; 2 ms step
98; full-body ground contact 91 (no change); elliptic friction cone + 100 iterations 93. With 200
more runs: 100 iterations 196, 100 iterations + 2 ms step 196. `pace.sim.go1` now uses MuJoCo's
default solver effort (`SOLVER_ITERATIONS` 100, line search 50) for every Go1-family scene. On the
CPU the solver stops once converged, so a job A walk takes no longer (5.5 s vs 6.5 s).
Every Go1 result above this section used the 1-iteration solver; their fall rates are too high.

Re-measured with the accurate solver (fall-focused walker, job A least-cost, side packs, 0.8 m/s,
200 runs each, clean = no fall and no stall):

- Today's motors (`go1_hl`, 145 N·m continuous): 40 kg 200/200, 45 kg 200/200, 50 / 55 / 60 kg
  196/200 each. 45 kg had no falls in 200 trips.
- Cooled knees (`go1_hl_cool`, 174 N·m continuous, HYPOTHETICAL): 65 kg 199/200, 75 kg 197/200,
  80 kg 192/200, 85 kg 195/200.
- Joint energy per trip is lower too (45 kg: 437 kJ vs 486 kJ with 1 iteration).

## Load limit with accurate physics (HYPOTHETICAL robots, PRELIMINARY, simulation only)

Fall-focused walker, job A least-cost, side packs, 0.8 m/s, accurate contact solver; clean trips
(no fall, no stall), 100 trips per load (200 where listed in the section above):

- Today's motors (`go1_hl`, 145 N·m continuous): 65 kg 94 %, 70 kg 80 %, 75 kg 63 %, 80 kg 31 %,
  90 kg 0 % (about 50 falls per trip: it can no longer stand). Practical limit about 60 kg (98 %).
- Cooled knees (`go1_hl_cool`, 174 N·m continuous, HYPOTHETICAL): 90 kg 93 %, 100 kg 71 %,
  110 kg 1 %, 120 and 130 kg 0 %. Practical limit about 85 kg (97.5 %).
- In both, the hottest knee reaches its continuous limit on the job (today's motors from about
  55 kg, cooled from about 90 kg) and is held there; past that the falls climb quickly.

## Retrain under accurate physics, and a gyro-stabilised pod (HYPOTHETICAL, PRELIMINARY, simulation only)

- Retrain: `configs/experiments/go1_hl_cool_accurate.yaml` (cooled-knee robot, loads 60-103 kg,
  accurate contact solver, fall rule at the route-run tilt; run `20261115_221007_go1_finetune`,
  14 min). Checkpoints tested on job A at 90 kg (60 trips each): iterations 500-3000 gave 51 / 58
  / 60 / 60 / 53 / 57 clean. Iteration 2000 (`go1_best_it2000.pt` in that run) with 150 more
  trips per load: 85 kg 150/150, 90 kg 149/150 (209/210 with the scan), 100 kg 141/150 (94 %);
  the walker before the retrain gave 97 % / 93-95 % / 71-75 %.
- Gyro pod: payload layouts `belly` (one pod slung under the belly) and `belly_gyro` (the same
  pod on a two-axis gimbal whose motors hold it level: 8 Hz PD, 300 N·m limit, HYPOTHETICAL).
  Job A, cooled knees, previous walker, 100 trips per load, clean at 85 / 90 / 100 kg: gyro pod
  97 / 95 / 82 %, fixed belly pod 97 / 100 / 80 %, side packs 97 / 93 / 75 %. Holding the load
  level makes no measurable difference: the falls come from the legs giving way, not load sway.

## Lidar-aware heavy carrier (HYPOTHETICAL robot, PRELIMINARY, simulation only)

The walker now also sees a lidar height scan: 35 ground heights on a 7 x 5 grid around the trunk
(0.75 m behind to 1.5 m ahead, +-0.57 m to the sides at the heavy carrier's size), turned to its
heading and refreshed at 10 Hz (`Go1Env(height_scan=True)`, `pace.sim.go1.SCAN_*`). With sensor
noise on, the scan also gets 3 cm noise per point, a +-5 cm bias per episode, 5 % dropped points
and occluded chunks (a block of points missing for 0.2-1 s). Rocks can now come in clusters
(`add_rocks(cluster=...)`). The walker network is widened to 83 inputs with the new weights at
zero, so it starts as the blind walker. Training: `configs/experiments/go1_hl_cool_lidar.yaml`
(cooled-knee robot, 60-103 kg, clustered rock fields up to 15 cm on the patches, accurate
physics; run `20261116_001412_go1_finetune`, 16 min; walker `go1_lidar_best.pt`).

Blind (`go1_best_it2000.pt`) vs lidar-aware, job A least-cost, 0.8 m/s, side packs, 150 trips per
load, clean (no fall, no stall): 90 kg 100 % / 99.3 %, 100 kg 94 % / 99.3 %, 110 kg 39 % / 97.3 %.
60 held-out Quincy patches (20 s, steep ground included, sensor noise on), falls blind / lidar at
90 / 100 / 110 kg: no extra rocks 12 / 7 / 22 % vs 3 / 8 / 7 %; clustered rocks up to 15 cm
10 / 13 / 23 % vs 5 / 5 / 7 %; dense rocks up to 20 cm 20 / 25 / 28 % vs 12 / 20 / 18 %.

## Power and energy per terrain type, and the route priced in dollars (HYPOTHETICAL robot, PRELIMINARY, simulation only)

Battery power is built joint by joint from an RMD-X15-450-class motor (ESTIMATE, reseller copies
of the datasheet: Kt 5.8 N·m/A, 0.08 ohm): mechanical work, gearbox loss (90 %, ASSUMPTION),
copper heat 3·R·(tau/Kt)^2, driver loss (95 %, ASSUMPTION) and 150 W for computer and lidar
(ASSUMPTION). 21,600 walks of the lidar heavy carrier (150 Quincy patches x 4 headings x 3
hidden-rock levels x 0/30/60/90 kg x 0.5/0.8/1.1 m/s) give, at 0.8 m/s on rock-free patches:

| Load | Battery power | Energy | Copper heat share |
|---|---|---|---|
| 0 kg | 1.71 kW | 807 Wh/km | 20 % |
| 60 kg | 1.78 kW | 718 Wh/km | 37 % |
| 90 kg | 2.01 kW | 816 Wh/km | 44 % |

- Copper heat is the part that grows with load. Regen would give back 7-9 %. Faster walking
  costs less per km (60 kg: 950 Wh/km at 0.4 m/s, 650 at 0.95 m/s).
- Terrain at 60 kg, 0.8 m/s: +20 % grade costs about 40 % more per km than level ground, rough
  lidar ground (top quarter) +16 % over the average patch, hidden 20 cm rocks +6 %. Uphill patches also stall the walker
  in 17 % of crossings, and 90 kg roughly doubles falls on every patch type.
- An effort model (power, speed, fall and stall hazard from grade, roughness, 90th-percentile
  slope, load and speed) predicts power on held-out patches with R² 0.95 and speed with R² 0.91.
- Job A, 2 m grid, edge price = time x ($48.4/h robot + operator) + kWh x $0.145 + falls x
  $2,000 (ASSUMPTION) + assists. Walked 30 times each with the lidar carrier at 0.8 m/s:

| Route (60 kg) | Length | Battery energy | Falls/trip | Clean trips | $/trip |
|---|---|---|---|---|---|
| shortest | 360 m | 0.30 kWh | 9.9 | 0 % | $19,800 |
| fastest (model) | 385 m | 0.24 kWh | 1.3 | 0 % | $2,612 |
| least energy (model) | 393 m | 0.24 kWh | 0 | 100 % | $6.88 |
| least $ (model) | 406 m | 0.24 kWh | 0 | 100 % | $6.99 |

  At 90 kg: shortest 14.9 falls/trip, fastest 1.7, least energy and least $ 100 % clean
  (0.27 kWh). The model ranks the routes right. Its absolute fall rates are off: about 0.3/trip
  predicted on the clean routes (0 walked), and too low on the shortest (5.4 predicted vs 9.9
  walked). The random patches are harsher than job A's corridor. Electricity is cents per trip;
  time and falls set the price.
- Against published specs (battery / runtime), the carrier draws 3-4x more than Spot (376 W),
  ANYmal D (466-622 W) or a Unitree B2 with 20 kg (≤ 560 W, 1.9 Wh/km/kg vs our 4.9 at 60 kg).
  The sim walker is a scaled Go1 policy, not tuned for efficiency, so compare effects, not
  absolute energy.
- Scripts and figures: `data/interim/cost/scripts/` (`power_model.py`, `patch_energy.py`,
  `terrain_effort.py`, `route_cost.py`, `route_validate.py`, `effort_figures.py`,
  `benchmarks.py`); outputs in `data/interim/cost/patch_energy/`. `follow_route_go1` takes
  `on_step=` for per-step logging such as the power model.

## Balance view and balance stress test (HYPOTHETICAL robot, PRELIMINARY, simulation only)

Runs in this section: Linux x86-64 cloud container, Python 3.12, MuJoCo 3.17.0, 4 Dec 2026,
run folder `20261204_074630_stress`. Rebuild with `pace stress --seeds 30 --workers 4`
(figure: `reports/figures/stress_ladder_carrier90.png`).

**Look.** `pace film <demo>` renders a demo run to mp4 with sky, a sun that casts the robot's
shadow, a natural ground texture, a smooth follow camera and a HUD; `pace demo <demo>
--cinematic` shows the same live (key B toggles the markers). Markers: centre of mass, the
box the four feet span, feet in contact, contact force arrows, the capture point and
footprints (`pace.sim.look`, `pace.sim.balance`). The look never changes the physics (test
`test_cinematic_look_keeps_the_physics`). `--push 1.2` shoves the robot sideways every 3 s.

**Sensor view** (key L live, on in films). One height network draped on the ground around the
robot: the walker's 35 scan inputs (a fixed 7 x 5 grid that turns with it) as white nodes
and links on the true ground, the same grid continued faintly around it, dropped returns as
grey rings, IMU axes, and a HUD panel of this step's inputs and 12 joint targets. Inputs are
drawn as an ideal sensor would read them; the walker still gets its trained noise and bias
(`SensorOverlay(show_error=True)` draws it). ILLUSTRATIVE.

**Stress test.** Heavy carrier with cooled knees, 90 kg side packs, lidar walker
(`go1_lidar_best.pt`), flat ground, 0.8 m/s, 30 walks of 20 s per level. Percent of walks
that fall:

| Stress | Levels → fall rate |
|---|---|
| none | 0 % |
| side shove (velocity change) | 1 m/s 0 %, 2 m/s 13 %, 3 m/s 83 %, 4–5 m/s 100 % |
| sensor noise (× training noise) | ×4 0 %, ×8 13 %, ×16 100 % |
| control lag | 20–40 ms 0 %, 60 ms 3 %, 80–100 ms 100 % |
| motor strength | 80–70 % 0 %, 60 % 80 %, 50 % 100 % |
| ground friction | 0.3 0 %, 0.15 17 %, 0.08 100 % |
| load slid forward | 19 cm 0 %, 38 cm 53 %, 57 cm 100 % |
| load slid sideways | 9–19 cm 0 %, 28 cm 63 % |
| all at once (2 m/s, ×4, 40 ms, 80 %, 0.3, 19 + 9 cm) | 100 % |

Read: the walker tolerates each stress alone at moderate levels, has sharp cliffs (lag past
60 ms, motors under 70 %), and falls every time when moderate stresses combine. Training
never included shoves, lag, motor weakness or a sliding load, which is the next step
(a walker trained against these, with the capture point as an input or reward term).

### First balance-aware retrain (PRELIMINARY, simulation only)

`go1_hl_cool_balance.yaml` on Jay's Mac, 1,500 iterations in 8 min 21 s, run
`20261204_034342_go1_finetune`. Stress tests `20261204_034323_stress` (before) and
`20261204_035253_stress` (after), 30 walks per level, falls before → after:

| Stress | Before | After |
|---|---|---|
| none (capture margin, 5th percentile) | 0 (+9.0 cm) | 0 (+13.2 cm) |
| shove 2 / 3 m/s | 7 / 27 | 5 / 25 |
| noise ×8 | 6 | 1 |
| lag 80 ms | 30 | 2 |
| motors 60 % | 24 | 29 |
| friction 0.15 | 5 | 18 |
| load 38 cm forward | 14 | 30 |
| load 28 cm sideways | 19 | 0 |
| all at once | 30 | 30 |

A trade, not a win: better with lag, noise and a sideways load, worse on slippery ground and a
forward load, and on clean held-out Quincy patches it fell more (88 % load 0 → 17 %, 12 patches,
one fall ≈ 8 points). Not swapped in. Second try: `go1_hl_cool_balance_v2.yaml`. Mac baselines
differ slightly from the cloud run above (shove 2 m/s 7 vs 4 of 30).

### Second balance-aware retrain (PRELIMINARY, simulation only)

`go1_hl_cool_balance_v2.yaml` on Jay's Mac, 3,000 iterations in 16 min, run
`20261204_035407_go1_finetune`, stress test `20261204_041103_stress`. Falls out of 30,
before / v1 / v2: shove 3 m/s 27 / 25 / 22; noise ×8 6 / 1 / 7; lag 80 ms 30 / 2 / 3;
motors 60 % 24 / 29 / 25; friction 0.15 5 / 18 / 0; load 38 cm forward 14 / 30 / 0; load
28 cm sideways 19 / 0 / 0; all at once 30 / 30 / 30. Total over the 28 levels: 369 / 349 / 301.
Clean held-out Quincy patches at 88 / 100 / 117 % load: fell 0 / 0 / 8 % before, 8 / 8 / 17 %
after (12 patches; one fall ≈ 8 points); distance about the same (12.1–13.2 m vs 12.9–13.1 m).
Iterations 1000 and 2500 had no falls at 88 and 100 % load, but only the final weights were
kept; `finetune_go1` now keeps every evaluated checkpoint (`go1_finetuned_it<N>.pt`).
Shoves of 4 m/s and more topple every walker.

## Chaos events: obstacles the carrier senses and avoids (HYPOTHETICAL, PRELIMINARY, simulation only)

Linux x86-64 cloud container, Python 3.12, MuJoCo 3.17.0, 7 Dec 2026, run folder
`20261207_061125_chaos`. Rebuild with `pace chaos --seeds 10 --workers 4` (figure:
`reports/figures/chaos_carrier110.png`). Heavy carrier with cooled knees, 110 kg side packs,
lidar walker (`go1_lidar_best.pt`), first 122 m of job A's least-cost route, 10 trips per
point. Obstacles (`pace.sim.chaos`): boulders and crates that pop up on the route 6 m ahead,
rocks rolling across (0.6–1.5 m/s), people walking across (0.9–1.5 m/s, weaving ±13° and
changing pace ±10 %) and carts crossing or coming head-on (0.8–1.8 m/s). They do not react
to the robot. A HYPOTHETICAL 8-layer 360° lidar sees only obstacle points (ground filtered
out), with noise and dropped returns. Natural looks (lumpy rocks, slatted crate, people with
swinging limbs, hand cart) are drawn only; physics and lidar use simple shapes.

| Mode | Obstacles hit (all densities) | Falls caused by a hit | Falls per trip at 0.5 / 1 / 2 / 4 per 10 m | Trip time at 4 per 10 m |
|---|---|---|---|---|
| blind (follows route) | 353 / 682 (52 %) | 133 | 1.0 / 2.8 / 5.0 / 7.7 | 190 s |
| avoids, no motion estimate | 132 / 686 (19 %) | 52 | 0.9 / 1.5 / 2.5 / 2.1 | 199 s |
| avoids predicted paths | 17 / 687 (2.5 %) | 3 | 0.2 / 0.1 / 0.5 / 1.2 | 198 s |
| PACE: + load-priced bubble | 11 / 690 (1.6 %) | 4 | 0.3 / 0.2 / 0.6 / 2.0 | 215 s |

No chaos: 0 falls in 10 trips, 162 s. Median closest approach per obstacle: 0.9–1.2 m
predicted, 1.4–1.7 m PACE. Every hit left in the two predicting modes was a moving obstacle.

Read: seeing obstacles is not enough; estimating where moving ones will be cuts hits from
19 % to 2.5 %. Pricing a hit by the moving mass (110 kg load: ×2.29) keeps about half a meter
more clearance: 0 hits in 132 obstacles at 0.5–1 per 10 m (prediction alone: 6), but at
4 per 10 m it hits about as often (9 vs 7 of ~370) and falls more (2.0 vs 1.2 per trip), since
the wider bubble forces more dodging, and the dodging itself causes falls. An earlier run with
people walking in straight lines (`20261207_045650_chaos`) gave 0.9 % vs 2.6 %. Measured before
choosing the bubble: the walker's stopping distance from 0.8 m/s does not grow with load
(0.17 m empty, 0.09 m at 110 kg, 4 walks each), and its sidestep response is the same at
0–110 kg; in early trials sidesteps and backing up caused most falls at 110 kg, so the planner
dodges by turning and slowing only. Films: `/mnt/project-files/films/chaos_*` (showcase run
with one of each kind: `ChaosSetup(showcase=True)`).

Load sweep, predicted paths vs PACE, 1 and 2 obstacles per 10 m, 10 trips each
(`pace chaos --load-kg 0|60 --densities 1,2 --modes predict,pace`, runs
`20261207_171909_chaos` and `20261207_172353_chaos`; 110 kg from the run above):

| Load | Median gap, predicted / PACE | Obstacles hit, predicted / PACE | Falls, predicted / PACE |
|---|---|---|---|
| 0 kg | 1.0 / 1.0 m | 5 / 5 of 276 | 0 / 0 |
| 60 kg | 1.0 / 1.3 m | 7 / 2 of ~276 | 0 / 0 |
| 110 kg | 1.0 / 1.6 m | 8 / 2 of 276 | 6 / 8 |

Empty, PACE is the predicting planner (load factor 1); its gap and its lead in hits grow with
the load. Falls at 110 kg are about the same.

## Ground chaos: ice, mud, sand, gravel, loose rock and more under each foot (HYPOTHETICAL, PRELIMINARY, simulation only)

Linux x86-64 cloud container, Python 3.12, MuJoCo 3.17.0, run folders `20261207_214016_ground`
(walker as trained, with and without the slip reflex) and `20261207_234222_ground` (adds the
ground-trained walker). Rebuild with `pace ground --after <walker.pt> --seeds 20 --workers 4`
(figures: `reports/figures/ground_headline_carrier110.png`, `ground_trials_carrier110.png`,
`ground_models.png`). Heavy carrier with cooled knees, 110 kg side packs, lidar walker
(`go1_lidar_best.pt`), 20 walks of 20 s per bar at 0.8 m/s, heading held, sensor noise on.
13 grounds (`pace.sim.ground`), 6 edge layouts (stripes, left/right splits, a 7-ground course,
a patchwork) and 6 slopes. Models and math: `docs/engineering/GROUND_CHAOS.md`.

| Walker | Falls: 13 surfaces / 6 edge layouts / 6 slopes / all 25 | Speed kept vs firm | Median CoT |
|---|---|---|---|
| as trained | 34 / 73 / 52 / 48 % | 82 % | 1.32 |
| + slip reflex | 18 / 49 / 43 / 32 % | 62 % | 1.60 |
| ground-trained (v1) | 32 / 81 / 41 / 46 % | 78 % | 1.58 |
| ground-trained + reflex | 37 / 81 / 32 / 46 % | 62 % | 1.98 |

Single grounds, walker as trained (falls of 20): firm, grass, wet rock, moss, clay, gravel,
puddles 0-1; wet grass 5; sand 9; mud 17; loose rock 17; snow 19; ice 20. With the reflex:
snow 19 → 7, mud 17 → 8, loose rock 17 → 10, sand 9 → 5, wet grass 5 → 1; ice 20 → 17.
Mixed 7-ground course 17 → 4. Sinkage (mean in stance): clay 2.8 cm, sand 6.3, mud 5.0
(8.5 with the reflex: slower steps sink deeper), snow 4.1.

Read: the slip reflex (slow down while the feet slip, `SlipGovernor`) is the adaptation that
works: a third fewer falls overall, half on single surfaces, at the price of a quarter of the
speed and about a fifth more energy per meter. Ice stays out of reach for this walker at 110 kg
(friction 0.05-0.15). Fine-tuning the walker on random ground layouts (PPO, 1,000 iterations,
`configs/experiments/go1_hl_cool_ground.yaml`, run `20261207_221248_go1_finetune`) did not help
overall: it held loose rock (17 → 16), wet grass (5 → 0) and the 10° wet-grass ramp (20 → 5)
better and fell less on slopes, but fell more at ice edges and splits (edges 73 → 81 %), and
walked slower on firm ground. A second try with job-like forward commands, less special ground
and half the learning rate (`go1_hl_cool_ground_v2.yaml`) got worse as it trained (clean-ground
falls 0 → 25 % on the held-out Quincy check at iteration 500) and was stopped at 627. Likely
reason: the walker cannot tell the grounds apart (no ground input, no memory of past steps), so
it learns one cautious gait for all of them. Next step if pursued: give it a short history of
its own joint states, or a slip estimate as an input (adaptation module, as in RMA).
Third try (`go1_hl_cool_ground_v3.yaml`, runs `20261208_212843`, `_224712`, `_231436`
go1_finetune, resumed twice with `resume=` after machine restarts): 4 slip inputs (each foot's
stance slip speed), the slip reflex in the training loop, capture-point reward. Scored with the
reflex on, 25 cases × 10 seeds at 110 kg: walker + reflex 30 %, v3 at iteration 250 / 500 /
750 / 1000: 51 / 37 / 41 / 42 %. Iteration 500 fell less on slopes (48 → 32 %) but more at
edges (35 → 55 %). Not swapped in; the reflex on the original walker stays the best fall
protection on these grounds.
Ground adaptation module (RMA-style, `pace.train.adapt`, `pace ground-adapt`, docs/engineering/
GROUND_CHAOS.md 4b): a 1-D convolution over the last ~1 s of the robot's own sensing
estimates grip and sinkage under each foot. Held-out walks: sinkage R² 0.88 (0.8 cm mean
error), grip R² 0.46 (0.14 mean error in mu). Teacher walker with the TRUE ground facts as
input (`go1_hl_cool_ground_rma.yaml`, run `20261208_235842_go1_finetune`): 49 % falls with
the reflex (it500 60 %), vs 30 % for the original walker + reflex: fine-tuning is the weak
link, so phase 2 was not run on it. Estimate-driven reflex on the original walker
(`pace ground --adapt <module>`), 25 cases × 20 fresh seeds (200-219), 110 kg: falls
30.4 → 27.0 %, surfaces 19 → 16 %, edges 41 → 30 %, slopes 45 → 48 %, speed 0.45 → 0.37 m/s.
Same reflex with perfect ground knowledge, 10 seeds: 25.6 %. Still falling: ice (70 %),
loose rock, 10° wet-grass and mud ramps, downhill sand (slower made it worse there).
Terrain-aware walking (`pace.ground_nav`, `pace ground-nav table|classifier|trials`,
GROUND_CHAOS.md 4c), 110 kg, walker + estimate reflex. Per-terrain trials (20 walks each,
seeds 300-319): falls ice 85 %, snow 45, loose rock 40, mud 25, sand 10, all others 0;
cost per meter (time + 300 s per fall): firm 1.9 s/m, wet rock 2.0, gravel 2.8, moss 4.0,
clay 4.6, grass 4.7, puddle 4.8, wet grass 5.1, sand 12, loose rock 23, mud 24, snow 49, ice 72.
Camera ground classifier (painted sim textures, much easier than real images): 80 % right on
6 unseen fields (ice taken for snow 30 %, mud for clay 21 %, loose rock for gravel 19 %).
Crossing 20 fresh random fields (seeds 20-39; tuned on 10-19): falls per crossing straight
3.05, prior-scan route 1.05, prior scan + live camera 1.2, live camera alone 3.4 (4 m view: it
finds bad ground too late and turns more); crossings without a fall 10 / 65 / 60 / 30 %; time
79 / 71 / 71 / 87 s; energy 80 / 66 / 67 / 85 kJ. Time on ice, snow, mud, loose rock or sand:
41 / 9 / 9 / 16 %.
Prior-scan route, tuned for zero falls (SIMULATION ONLY, PRELIMINARY, 20 fresh fields, seeds
40-59, tuned on 10-19). Old route (classifier v1, estimate reflex): falls per crossing 1.20,
clean 45 %, 76 s, 69 kJ. New defaults (classifier v2, 3 looks per block in the scan, any ground
with a fall hazard above 0.01 per m kept out (+200 s/m), route may stray 7.5 m, no slip reflex
on a planned route): 1.10, 55 %, 49 s, 62 kJ. Most remaining falls come with the knee motors
near their heat limit: at 110 kg the knee runs at about 93 % of rated torque on firm ground
(90 kg 85 %, 70 kg 76 %), and standing still does not cool it. What-if with knee/hip rated
torque x1.15 (better cooling, `RATED_SCALE`): 0.35 falls, 70 % clean, 48 s, 58 kJ (x1.3 and
x1.5 the same). 100 kg with today's motors: 0.80. The 7 falls left at x1.15 are on mud, snow
or gravel the map knew about (no way round, or a cut corner), all while turning at the cap.
Camera classifier v2 (width 32, 48 training fields, 14 epochs): 90.6 % on 6 unseen fields
(v1 80 %); weakest clay 74 % (taken for mud, the safe direction).
Job A with ground types (SIMULATION ONLY, PRELIMINARY, one painted layout, one run each;
`pace.ground_nav.JobWalk`): random 2.5-7 m blobs of the 13 grounds (45 % firm) along the
Quincy job A route, 110 kg. Prior-scan route (ground cost + slope price, soft 8 m corridor
around the slope route) vs ground-blind slope route with the estimate reflex. With knee cooling
+15 % (what-if): falls 25 vs 24, time 575 vs 931 s, energy 819 vs 963 kJ. Today's motors: 101 vs
68 falls, 873 vs 742 s. The ground cost table was measured on flat ground; on 7-12 degree hills
moss, wet grass and puddles tip the carrier too, so detours off the slope route add falls.
Unconfined, the ground planner left the slope corridor and fell 145 times (cooled).
Curated job A layout (`JOB_LAYOUT = "curated"`, `job_curated`: grounds placed by the land's
shape, troublesome ones rare: puddles/mud in hollows, snow/ice on the highest 6 %, loose rock on
slopes over 14 degrees, grass/moss/sand meadows off the line; a made-up layout for films, not a
survey). Scan route with every troublesome ground kept out (+2000 s/m) and cells steeper than
12 degrees kept out (+4000 s/m), one run each: knee cooling +15 % what-if 0 falls, 527 s,
523 kJ (ground-blind slope route 3 falls, 721 s, 597 kJ); today's motors 23 vs 26 falls.
Without the steep keep-out (cooled) the scan route fell 12 times, 11 of them on one 20-34
degree bank it took to get round a puddle.
Films: `/mnt/project-files/films/ground_chaos/` (7-ground course, walker vs walker + reflex).

## Go1 walk table on made-up terrain (PRELIMINARY, simulation only)

`uv run pace run configs/experiments/terrain_walks.yaml robot=go1_rand walker=go1_ppo
"presets=[runs/20261114_031506_go1_finetune/go1_finetuned.pt]" steps=1000 workers=12`:
1,440 walks (4 slopes × 3 roughness × 8 headings × 3 loads × 5 seeds) in 23 s, run
`20261114_161536_terrain_walks`, into `site=synth` next to the Leaper's 1,440. Robot `go1_rand`
draws Playground's physics randomisation per walk, so seeds differ. Share of walks that fell:

| slope | load 0 / 20 / 40 %, Go1 fine-tuned | load 0 / 20 / 40 %, Leaper stock trot |
|---|---|---|
| 0° | 2 / 4 / 9 % | 0 / 2 / 2 % |
| 2° | 3 / 6 / 15 % | 2 / 6 / 19 % |
| 4° | 2 / 12 / 16 % | 10 / 21 / 32 % |
| 6° | 2 / 7 / 20 % | 25 / 40 / 48 % |

Go1 speed stays 0.65-0.70 m/s at every slope and load (Leaper 0.22-0.54). Go1 mechanical energy
≈ 150 / 153 / 164 J per metre at 0 / 20 / 40 % load. 8 of 1,440 Go1 walks drifted backwards and
were stopped at the patch edge (not falls).

## Deck numbers that drifted

Listed with sources in [DECK_MAP.md](DECK_MAP.md#deck-numbers-to-update-re-run-on-jays-mac-29-oct-simulation-only):
zigzag no longer falls; rubble 5/8 cm and step 8 cm counts; fast-trot speeds
0.744 / 0.689 / 0.656 m/s; ≈ 5,500 env steps a second on one Mac core (the deck's 1,900 is
env steps on the cloud CPU); SAC training rate not re-timed yet.

## Open items

- Henry's modules: terrain tiles (`load_site`), walk table storage, models, planner, cost.
- SAC walkers: train on slopes and rough tiles (so far flat ground only), pick how to choose
  the seed that goes on the walker ladder, and draw the learning curves (deck slots 30, 31).
- A SAC policy only walks straight ahead; following a job route needs steering (the trot is
  steered by biasing its hips). Decide how before the walker ladder on job A.
- CMA-ES-tuned trot (it should target uphill and loaded walking, where the stock trot fails).
- Replace the stand-in Quincy read and route planner in `pace.play` with `lidar.read_window`,
  `site.load_site` and `pace.planner` once they land.
- Walk real lidar tiles: `load_site` has to hand `pace.sim` a height grid
  (`pace.sim.heightfield.HeightTile`, refined to 5 cm); `TileGrid` holds features only.
- Review the scaled robot's numbers (15 kg, 80 N·m, stock armature and damping) together.
- Re-run the payload and terrain experiments on a Mac and compare with the Linux numbers.
- `.github/CODEOWNERS` once both GitHub handles are confirmed.
- `pace play` on Windows / Linux: should run with plain Python (no `mjpython` needed) but is untested.
- Build and try the Dockerfile on a machine with Docker; run the manual macOS CI job once.
