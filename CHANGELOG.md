# Changelog

Version lives in `pyproject.toml` only; tag releases as `v<version>` (see
`.github/workflows/release.yml`). All results are simulation only.

## Unreleased

- Sensor view: one height network wrapped on the ground around the robot. The walker's 35
  scan inputs are its white nodes and links (at the heights it read), the same grid continues
  faintly around it at the true ground height, and the last 8 scans fade as ghost nodes;
  replaces the cyan mesh and rays.
- `pace film`: a demo run rendered to mp4 with sky, shadows, a follow camera, balance markers
  (centre of mass, foot box, capture point, contact forces) and a HUD; `--push` shoves it.
  `pace demo --cinematic` shows the markers live (key B).
- `pace stress`: the heavy carrier under shoves, sensor noise, lag, weak motors, low
  friction and a shifted load, with a fall-rate figure.
- `pace demo` and the `demos/` launchers: the progress deck's job A runs played live, with
  comparisons side by side on one clock.
- `pace demo lineup` shows every robot we tried; `leaper-gait`, `go1-gait`, `carrier-75kg` and
  `carrier-90kg` compare the original gaits with the updated walkers and motors.
- Robot `leaper_phys`: the Leaper scaled to 15 kg with 80 N·m motors and a boxed payload, so
  a load changes speed, energy and falls. The stock `leaper` is unchanged.
- Height tiles under the robot as a MuJoCo heightfield (`pace.sim.heightfield`,
  `pace.sim.model`, `pace.sim.env`); falls are measured above the local ground.
- `sim.walk()` on a tile at all 8 headings; `pace walk-terrain` and `terrain_walks.yaml`
  log walks on made-up tiles into `site=synth`; `payload_check.yaml`.
- `pace report load`: figure of what a load does to speed, energy and falls.
- `job_routes.yaml`: the Quincy job A batch (3 trots × 2 routes × 3 loads × 3 seeds) as a
  `pace run` experiment; `pace.play.follow_route` walks one route with no window.
- `pace report dataset` (deck slot 23), `pace report routes` and `pace report pipeline`.
- Robot `go1` (Unitree Go1 from MuJoCo Menagerie, Playground's joystick task in CPU MuJoCo,
  payload box, height tiles) and walker `go1_ppo` (Playground's PPO policy converted from
  ONNX, or a fine-tuned `.pt`). `go1_finetune.yaml` fine-tunes it with rsl_rl PPO on Quincy
  patches with payload; `pace.play.follow_route_go1` walks job routes with it. Assets are
  fetched at pinned commits into `data/external/` (now gitignored).
- SAC walker training (`pace.train`): `LoadEnv` adds the load fraction to the observation,
  `sac_train.yaml` trains the base walker with ARC-RL's SAC agent (one run per seed, learning
  curve and checkpoint in the run folder), `sac_finetune.yaml` continues it through the load
  stages 10 → 20 → 40 % with the 90 % stop rule. Walker `sac:<checkpoint file>` runs a trained
  policy anywhere a walker is used (`sim.walk`, the walk table).

## 0.1.0 (initial setup)

- Setup on macOS with uv and Python 3.12; ARC-RL Leaper as a pinned submodule; `pace doctor`.
- Stock gait check (`pace gait-check`): presets × payloads × seeds, videos, per-step log.
- Live viewer (`pace play`): steer, change speed and payload, shove, leg loss.
- Walk table (`pace walk-log`): `WalkRecord` rows, site-partitioned Parquet.
- Layout follows the master deck: section packages, slide-11 contract stubs with xfail tests,
  `configs/metrics.yaml` semantic layer, deck map, roadmap, reports folders.
- Structure for growth: `pace.core` shared types and protocols, name registries for robots /
  walkers / terrains / planners, validated experiment configs (`pace run`), run folders with
  provenance, `--workers` parallel runs, CLI package with `--verbose`, wheel with configs,
  release workflow, Dockerfile for headless runs.
- Shared AI context (`AGENTS.md`, `CLAUDE.md`), setup guide for a new teammate.
