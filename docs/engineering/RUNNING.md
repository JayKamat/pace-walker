# Running PACE: every OS, every robot, every demo and helper script

Everything here is **simulation only**; the heavy carrier is a hypothetical robot. Install
first: [SETUP.md](SETUP.md). Each number these commands print is listed, with its run folder,
in [STATUS.md](../project/STATUS.md).

## 1. One command: check a clone end to end

| OS | Command | What it does |
|---|---|---|
| macOS, Linux | `./scripts/reproduce.sh` | setup check, robot models at pinned commits, all tests, every robot's job A run without a window, effort model fit, job A routes priced in dollars (about 6 min) |
| macOS, Linux | `./scripts/reproduce.sh --full` | the above, then the headline studies: priced routes walked, obstacles, ground, mixed-ground crossings, balance stress (an hour or more) |
| Windows (PowerShell) | `powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1` | the same quick check |
| Windows (PowerShell) | `powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1 -Full` | the same full check |

New outputs go to `runs/` (timestamped run folders) and `runs/reproduce/`; nothing shipped is
overwritten.

## 2. By operating system

| | macOS (Apple Silicon or Intel) | Linux | Windows 10/11 |
|---|---|---|---|
| Install | `./scripts/setup.sh` | `./scripts/setup.sh` | `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` |
| Live demos | double-click a `.command` launcher in [demos/](../../demos/), or `uv run pace demo <name>` | `uv run pace demo <name>` (needs a desktop) | double-click a `.bat` launcher in `demos\`, or `uv run pace demo <name>` |
| Drive the robot | `uv run pace play` (re-launches under `mjpython` by itself) | `uv run pace play` | `uv run pace play` |
| No window | `uv run pace demo <name> --headless` | same | same |
| Films (mp4) | `uv run pace film <name>` | `uv run pace film <name>` (uses `MUJOCO_GL=egl`; a server without a GPU: `MUJOCO_GL=osmesa`) | `$env:MUJOCO_GL="glfw"; uv run pace film <name>` |
| Tested | yes, every command | CI runs lint, tests and a simulation smoke test on Ubuntu | not run by us: every locked package has a Windows wheel and the code has no macOS-only path outside `pace play`'s `mjpython` step, but expect to report issues |

The same `uv run ...` commands work in PowerShell; write paths with `\` or `/`.

### Windows, step by step

Not yet run on a Windows machine by us; each step below is the Windows form of a step we run on
macOS and Linux. Use PowerShell (Start menu, type "PowerShell").

1. Install git from [git-scm.com](https://git-scm.com/download/win) (defaults are fine) and uv:
   `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`. Close and reopen PowerShell.
2. Get the code:
   ```powershell
   git clone --recurse-submodules https://github.com/JayKamat/pace-walker.git
   cd pace-walker
   ```
3. Install and check (Python 3.12, every package, `pace doctor`, the tests):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
   ```
4. Check everything end to end, about 6 min (add `-Full` for the headline studies):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1
   ```
5. Watch the robots: in File Explorer open `pace-walker\demos` and double-click a `.bat` file
   (`Slide 7 - Blind vs lidar.bat`, `Robot lineup - every robot we tried.bat`, ...), or
   `PACE demo menu.bat` for the list. In PowerShell the same is `uv run pace demo <name>`.
6. Drive the course robot yourself: `uv run pace play` (keys print at start).
7. Render a film: `$env:MUJOCO_GL="glfw"; uv run pace film carrier`
   (written to `data\interim\films\carrier.mp4`).
8. Run any study from section 5 the same way, for example
   `uv run pace chaos --seeds 10 --workers 4`. Long commands written over several lines with
   `\` in this guide go on one line in PowerShell.

If PowerShell says "running scripts is disabled", keep the `-ExecutionPolicy Bypass` part as
written above. If `uv` is not found, reopen PowerShell after installing it.
In Docker (headless only; the image builds from the `Dockerfile` but we have not run it):
`docker build -t pace . && docker run --rm pace pace doctor`.

## 3. Every robot

One command measures any robot on flat ground and prints falls, distance, speed and energy:
`uv run pace gait-check --robot <robot> --walker <walker> --presets <setting>` (a few seconds;
add `--video` for clips, `--payloads 0,0.2,0.4` for loads as a fraction of body mass).

| Robot (`--robot`) | What it is | Walker and setting | Watch it on job A | Train or fine-tune it |
|---|---|---|---|---|
| `leaper` | ARC-RL course robot, 0.22 kg, 150 N·m motors (a load barely changes it) | `cpg`, presets `slow,medium,fast` | `uv run pace play` | hand-made trot (no training) |
| `leaper_phys` | the Leaper scaled to 15 kg, 80 N·m, boxed payload | `cpg` (and `sac`) | `uv run pace demo leaper-gait`; `uv run pace play --robot leaper_phys --job A --route least_cost --terrain-gait` | `uv run pace run configs/experiments/sac_train.yaml`, then `sac_finetune.yaml` |
| `go1` | Unitree Go1, 12.7 kg (MuJoCo Menagerie, Playground task) | `go1_ppo`, `pretrained` or `runs/20261114_031506_go1_finetune/go1_finetuned.pt` | `uv run pace demo go1-gait`, `leaper-vs-go1` | `uv run pace run configs/experiments/go1_finetune.yaml` |
| `go1_rand` | the Go1 with physics randomised per walk (for walk-table data) | `go1_ppo` | — | — |
| `go1_go2knee` | the Go1 with the Go2's stronger knees | `go1_ppo`, `runs/20261114_193505_go1_finetune/go1_finetuned.pt` | `uv run pace demo lineup` | settings in that run folder's `config.yaml` |
| `go1_xl` | HYPOTHETICAL Go1 scaled 1.6x, about 52 kg | `go1_ppo`, `runs/20261114_195942_go1_finetune/go1_finetuned.pt` | `uv run pace demo lineup` | settings in that run folder's `config.yaml` |
| `go1_hl` | HYPOTHETICAL heavy carrier: Go1 scaled 1.886x, 85.5 kg, 450 N·m peak, 145 N·m rated, motor heat | `go1_ppo`, `runs/20261115_113954_go1_finetune/go1_finetuned.pt` | `uv run pace demo motor-heat`, `carrier-75kg` | `configs/experiments/go1_hl_zero_fall.yaml` |
| `go1_hl_cool` | the heavy carrier with 174 N·m rated joints (cooling what-if) | `go1_ppo`, `runs/20261116_001412_go1_finetune/go1_lidar_best.pt` (lidar walker) | `uv run pace demo carrier`, `blind-vs-lidar`, `routes`, `carrier-90kg` | `configs/experiments/go1_hl_cool_lidar.yaml` (also `_accurate`, `_balance`, `_ground` YAMLs) |
| `anymal_c` and the lineup robots (Bastion, Queen, Tick, Spot, Go2) | other robots we tried; those without a walker stand still and say so | — | `uv run pace demo lineup` | — |

Training runs PPO on the CPU (256 robots in parallel; about 10 min for a Go1 fine-tune on a
14-core laptop) and writes `runs/<time>_go1_finetune/`. What each shipped walker is and which
demo uses it: [runs/README.md](../../runs/README.md).

## 4. Every demo

`uv run pace demo` opens a menu; `uv run pace demo <name>` plays one live (keys: Space pause,
Up/Down speed, R replay, N new seed, C camera, B balance markers, L lidar scan, Esc quit);
`--headless` prints falls, stalls and minutes per trip instead; `--cinematic` adds sky, shadows
and balance markers; `uv run pace film <name>` renders an mp4.

| Name | What plays | Launcher in `demos/` (`.command` on macOS, `.bat` on Windows) |
|---|---|---|
| `carrier` | lidar walker, 110 kg, least-cost route | `Slide 1 and 4 - Heavy carrier 110 kg` (and `Balance view - ...` with `--cinematic`) |
| `leaper-vs-go1` | course robot vs Go1, 40 % load | `Slide 5 - Leaper vs Go1` |
| `motor-heat` | 90 kg on today's motors vs cooled knees | `Slide 6 - Motor heat limit` |
| `blind-vs-lidar` | blind vs lidar walker, 110 kg | `Slide 7 - Blind vs lidar` |
| `routes` | shortest vs least-cost route, 60 kg | `Slide 12 - Shortest vs least-cost route` |
| `lineup` | every robot we tried | `Robot lineup - every robot we tried` |
| `leaper-gait` | stock trot vs terrain-aware trot | `Gait win - Leaper stock vs terrain-aware` |
| `go1-gait` | pretrained vs fine-tuned Go1 | `Gait win - Go1 original vs fine-tuned` |
| `carrier-75kg`, `carrier-90kg` | original gait vs lidar walker on today's motors vs cooled knees | `Carrier 75 kg - ...`, `Carrier 90 kg - ...` |

## 5. Studies (the numbers in the report)

| Study | Command | Time (14-core laptop) |
|---|---|---|
| Stock trot, 3 presets x 3 loads x 5 seeds | `uv run pace gait-check --workers 4` | seconds |
| Walk table, flat and made-up terrain | `uv run pace walk-log --workers 4`, `uv run pace walk-terrain --workers 4` | seconds, ~3 min |
| Any experiment YAML | `uv run pace run configs/experiments/<name>.yaml workers=4` | varies |
| Obstacles: blind, static, predict, PACE | `uv run pace chaos --seeds 10 --workers 4` | tens of minutes |
| Ground trials with the ground estimator | `uv run pace ground --seeds 20 --workers 4 --adapt runs/ground_models/ground_adapt_module.pt` | tens of minutes |
| Mixed-ground crossings | `uv run pace ground-nav trials --adapt runs/ground_models/ground_adapt_module.pt --classifier runs/ground_models/ground_camera_classifier_v2.pt --first-seed 40 --workers 4` | minutes |
| Balance stress test | `uv run pace stress --seeds 30 --workers 4` | minutes |
| Walkers side by side under stress (video and chart) | `uv run pace compare --help` | minutes |
| Effort model, route prices, priced routes walked | [data/README.md](../../data/README.md#re-running-a-study-script) | 1 min, seconds, ~30 min |
| Report and deck figures | `uv run pace report <name>`, `uv run python reports/final/make_figures.py` | seconds |

## 6. Helper scripts

The one-off study scripts behind STATUS.md are kept, with their results, under
`data/interim/<study>/scripts/`. Run them from the repo root with `uv run python <path>`; each
one's docstring gives its arguments. They are records of how a number was made, not part of the
package, so they are not linted.

**Heavy carrier: effort, cost and route studies (`data/interim/cost/scripts/`)**

| Script | What it does |
|---|---|
| `benchmarks.py` | Reference robots vs our HYPOTHETICAL heavy carrier: average power and energy per km per kg. Published figures (ESTIMATE: maker or reseller spec ... |
| `candidates.py` | Candidate routes for job A on the Quincy lidar map (PROTOTYPE, waits for pace.planner). |
| `ckpt_pick.py` | Every exported checkpoint of a run on job A least-cost at one payload (noisy seeds, what-if rated torque). |
| `ckpt_pick_scan.py` | Every exported checkpoint of a run on job A least-cost at one payload (noisy seeds, what-if rated torque). |
| `cost_figure.py` | Figure: candidate routes, reliability vs payload, $ per kg delivered, cooled-motor what-if. |
| `cost_model.py` | Cost per job (PROTOTYPE of the configs/metrics.yaml formula). |
| `cost_simple.py` | Simple cost-vs-payload picture: what does it cost to deliver 300 kg over job A, by load per trip. Bars = expected $ for the whole job (trips x ... |
| `effort_figures.py` | Figures for the terrain effort study (SIMULATION ONLY, HYPOTHETICAL heavy-lift Go1). |
| `export_ckpt.py` | Export one rsl_rl checkpoint of a go1_finetune run as a go1_ppo walker (.pt). |
| `fall_map.py` | Map: where the fall-focused walker still falls (40-50 kg), global vs lidar-refined route, with a goal close-up. |
| `hl75_figure.py` | 75 kg setup summary: what was tried, where it still falls, what a fall looks like. |
| `lidar_eval.py` | Blind vs lidar-aware heavy carrier: job A trips (scan noise on) and held-out rocky patches. |
| `lidar_figure.py` | Blind vs lidar-aware heavy carrier: job A clean trips and rocky-patch falls. |
| `limit_figure.py` | Load limit with accurate physics: clean trips, time and motor heat vs payload, both robots. |
| `local_refine.py` | Real-time-lidar stand-in (PROTOTYPE): re-plan a global route on the fine lidar heightmap. |
| `patch_energy.py` | Energy per Quincy patch type for the HYPOTHETICAL heavy-lift Go1 (lidar walker), SIMULATION ONLY. |
| `payload_showcase.py` | Showcase: our heavy carrier's payload limit against reference lines (production quadrupeds' published payload ratings, and our first upscaled ... |
| `physics_check.py` | Is the 75 kg fall a physics-simulation artefact? Re-walk job A with different physics settings. Settings: base (Playground's: 4 ms step, pyramidal ... |
| `physics_figure.py` | Before / after the contact-solver fix: clean trips vs payload (fall-focused walker, job A). |
| `power_model.py` | Electrical power of the HYPOTHETICAL heavy-lift Go1, joint by joint (PROTOTYPE, ESTIMATE). |
| `power_range.py` | Power, range and $ per job vs forward speed at one payload (job A least-cost, noisy seeds). Electrical power = joint mechanical energy / ... |
| `route_cost.py` | Cost-optimal route for job A from the terrain effort model (SIMULATION ONLY, PROTOTYPE; waits for Henry's pace.planner / pace.cost). |
| `route_validate.py` | Walk the priced job A routes with the lidar heavy carrier and measure what they cost (SIMULATION ONLY, HYPOTHETICAL robot): battery energy by part ... |
| `sweep.py` | Walk every candidate route x payload x speed x seed with the best heavy-lift walker (side packs, sensor noise). |
| `terrain_effort.py` | Terrain effort model for the HYPOTHETICAL heavy-lift Go1 (SIMULATION ONLY, PROTOTYPE). |

**Go1, Go1-XL and heavy carrier: training checks, held-out evaluation, clips (`data/interim/gold/scripts/`)**

| Script | What it does |
|---|---|
| `before_after_clip.py` | Side-by-side clip: pretrained vs fine-tuned Go1 on the same held-out Quincy patch and load. |
| `energy_ladder.py` | Mechanical energy per metre and speed for Go1 sizes x payloads, flat and Quincy (simulation). |
| `eval_go1.py` | Before/after on held-out Quincy patches: walk forward 0.8 m/s for 20 s from each patch's west edge at 0 / 20 / 40 % load. |
| `eval_heavy.py` | Held-out Quincy patches (40) at 0 / 50 / 100 / 150 % load: before vs after heavy-load training. |
| `eval_hl.py` | Heavy-lift Go1 (go1_hl): 40 held-out Quincy patches at 0-100 kg for one or more walkers. |
| `eval_knee.py` | 40 held-out Quincy patches at 0-200 % load: stock-knee heavy walker vs Go2-knee walker. |
| `eval_xl.py` | 40 held-out Quincy patches: the Go1-XL at 0 / 25 / 50 / 75 kg, before and after training. |
| `go1_clip.py` | Playground's PPO-trained Go1 policy (ONNX) in plain MuJoCo, with PACE payload and terrain. uv run --with onnxruntime python go1_clip.py ... |
| `grid.py` | 3x3 video: rows = terrain, columns = payload. |
| `hl75_lock.py` | 75 kg job A lock-in: best heavy-lift walker, side packs, least-cost route, real seed variation (sensor noise), forward speed sweep. |
| `hl_lock_clip.py` | Stream a video of the locked setting: heavy-lift Go1, side packs, job A least-cost, sensor noise from ``seed``. Frames go straight to the file ... |
| `hl_lock_figure.py` | Figure for the payload lock-in: clean runs vs payload, map of fall/stall spots, knee heat. |
| `hl_payload_lock.py` | Highest clean payload on job A: best heavy-lift walker, side packs, least-cost route, noisy seeds. |
| `jobA_go1.py` | Job A with a Go1 policy: both routes x 0/20/40 % load x 3 seeds. |
| `jobA_hl.py` | Job A with the heavy-lift Go1: both routes x 0 / 25 / 50 kg x 3 seeds. |
| `jobA_xl.py` | Job A with the Go1-XL: both routes x 0 / 25 / 50 kg x 3 seeds. |
| `layout_eval.py` | Load placement study on the heavy-lift Go1: layouts x 50 / 75 kg on 40 held-out patches (20 s) and job A both routes (2 seeds). |
| `leaper_route_clip.py` | Record the Leaper (terrain-aware trot) following one job A route, matching route_clip_go1.py. |
| `leaper_vs_go1_stitch.py` | Leaper vs Go1 on job A, both routes, one clock, side by side, plus title and summary cards. |
| `pannier_eval.py` | Heavy-lift Go1 with side packs: the top-box walker vs the side-pack-trained walker. 40 held-out patches (20 s) and job A (3 seeds) at 50 / 75 kg. |
| `patch_sweep_go1.py` | The Leaper's 100-patch Quincy sweep (data/interim/quincy/01_terrain/patch_sweep.csv), redone with the Go1: same 30 m patches, 30 s walking east, a ... |
| `progression_clip.py` | One walker on a held-out Quincy patch with a load; frames + distance + fall to an .npz. |
| `progression_stitch.py` | 2x2 progression video from the four progression_clip.py clips. |
| `rock_sweep.py` | The Leaper's 100-patch Quincy sweep with made-up rocks on vs off, for one robot and payload. 30 m patches, 30 s walking east, a fall resets to the ... |
| `route_choice_video.py` | Explainer video: how PACE picks job A's route (stand-in planner, ILLUSTRATIVE risk curve). |
| `route_clip_go1.py` | Record the Go1 following one job A route (chase camera, route drawn on the ground, HUD). |
| `route_stitch.py` | Side-by-side job A video: least-cost vs shortest route, with an overhead map of both. |
| `size_ladder.py` | Size ladder: the same walker on Go1s scaled 1.0 / 1.3 / 1.6 / 2.0, payload 0-150 % of body mass, 40 held-out Quincy patches, 20 s at 0.8 m/s. |
| `size_reference.py` | Size reference: a 1.75 m person, the Go1 and the Go1-XL side by side (static pose, one scene). |
| `stages_clip.py` | One walker checkpoint on flat ground and on a held-out Quincy patch (10 s each), rendered. |
| `stages_stitch.py` | Grid video: one row per stage (flat \| Quincy), streamed to disk. |

**Leaper on the Quincy lidar: job A batches, slopes, clips (`data/interim/quincy/scripts/`)**

| Script | What it does |
|---|---|
| `balance_clip.py` | Before/after clip of the balance reflex at a fall site on a job A route, real speed, side by side. usage: balance_clip.py <route> <fall_number> ... |
| `batch.py` | Job A with the scaled Leaper: both routes x payloads x seeds (falls, stalls, time). |
| `batch_balance.py` | Job A x 2 routes x payload 0/20/40% x 3 seeds, balance reflex off vs on (simulation only). usage: |
| `batch_modes.py` | Job A x 2 routes x payload 0/20/40% x 3 seeds, for stock / balance / terrain-aware gait (simulation only). usage: |
| `climb.py` | Scaled Leaper on made-up slopes: which trot settings and balance reflex climb each slope. |
| `compare.py` | Real-speed comparison: stock Leaper on flat, leaper_phys on flat, leaper_phys on Quincy. |
| `dump_routes.py` | Writes the stand-in planner's job A routes (shortest, least cost) to a route file. |
| `fallmap.py` | Map of where the Leaper fell on each job A route, from the batch results. |
| `fallreel.py` | Clip of the seconds before and after a fall on a job A route. |
| `gaitopt.py` | Per-slope-band gait search (CMA-ES) for leaper_phys on made-up slopes. Simulation only. |
| `jobmap.py` | Map of job A on the Quincy slope map with the stand-in routes. |
| `jobs.py` | Stand-in route planner on the 2 m Quincy grid (ILLUSTRATIVE slope-risk curve). |
| `keyreel.py` | Real-speed reels at key points of a job A route (simulation only). usage: keyreel.py <route> <out.mp4> |
| `patch_sweep.py` | Scaled Leaper on 100 Quincy 30 m patches: falls and distance per patch. |
| `routevid.py` | Video of the Leaper following a whole job A route, sped up. |
| `side_by_side.py` | Whole job A route, balance reflex OFF vs ON, side by side on one clock, sped up (simulation only). usage: side_by_side.py <route> <out.mp4> ... |
| `side_by_side_modes.py` | Whole job A route, two control modes side by side on one clock, sped up (simulation only). usage: side_by_side_modes.py <route> <out.mp4> ... |

**SAC gaits, robot lineup clips and training tools (`data/interim/sac/scripts/`)**

| Script | What it does |
|---|---|
| `clip_gait.py` | One clip: a base gait (+ trained correction if a checkpoint is given) on a course. |
| `gaits.py` | Prototype (not in the package yet): three base gait structures with SAC learning on top. |
| `lineup_clip.py` | One 5 s clip of a candidate robot + its key facts. Each clip runs in its own process. |
| `lineup_stitch.py` | 3x3 snapshot sheet (first frame) and combined 5 s video of the candidate robots. |
| `mem_guard.py` | Memory guard for long training runs on the Mac. Ctrl-C to stop. |
| `stitch_gaits.py` | 2x2 labelled video from four clip_gait.py clips. |
| `train_gaits.py` | Train SAC on top of each base gait, side by side. |
| `watch.py` | Live view of headless training runs and the machine. Ctrl-C to quit. |
