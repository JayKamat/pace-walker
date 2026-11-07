# Status

Where the project stands, with the runs behind each number. Simulation only throughout.
Update this file in the same PR as the work it describes. Plan: [ROADMAP.md](ROADMAP.md).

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
| Walk table (`pace walk-log` → `data/processed/walks/site=flat/`) | 45 `WalkRecord` rows | ≈ 9 s serial, 2.8 s with `--workers 4` |
| Experiment YAMLs (`pace run`), run folders with config + git commit + versions | works | — |
| Wheel + sdist (`uv build`), configs bundled; works installed outside the repo | works | seconds |
| Docker image for headless Linux runs | written, **not built** (no Docker on the Mac) | — |
| ARC-RL controller CLI (`--video`, `--out`) | works | ≈ 1.4 s |
| ARC-RL `collect_dataset` (5 episodes) | works | ≈ 1.3 s |
| Hugging Face expert dataset (`leaper_cpg.hdf5`, 1000 episodes) | downloads | ≈ 13 s |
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

## Known limitation (parked)

**Payload has almost no effect on the stock Leaper.** The model weighs 0.22 kg in total,
but each motor gives up to 150 N·m and the joints have heavy armature and damping.
A 40 % load changes energy by under 0.1 %; the trot still walks carrying 100× its body
weight (22 kg) and only collapses at ≈ 400×. So absolute energy and CoT from this model are
not meaningful, and the payload question needs a physically scaled model. Decision
(29 Oct): keep the stock model for now; revisit the scale later.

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

## Deck numbers that drifted

Listed with sources in [DECK_MAP.md](DECK_MAP.md#deck-numbers-to-update-re-run-on-jays-mac-29-oct-simulation-only):
zigzag no longer falls; rubble 5/8 cm and step 8 cm counts; fast-trot speeds
0.744 / 0.689 / 0.656 m/s; ≈ 5,500 env steps a second on one Mac core (the deck's 1,900 is
env steps on the cloud CPU); SAC training rate not re-timed yet.

## Open items

- Henry's modules: terrain tiles (`load_site`), walk table storage, models, planner, cost.
- `sim.walk()` on terrain tiles and all 8 headings; SAC walkers.
- Payload scale fix (parked, see above).
- Terrain course under `pace play` (optional).
- Re-time SAC training speed on our laptops (deck slide 15).
- `.github/CODEOWNERS` once both GitHub handles are confirmed.
- `pace play` on Windows / Linux: should run with plain Python (no `mjpython` needed) but is untested.
- Build and try the Dockerfile on a machine with Docker; run the manual macOS CI job once.
