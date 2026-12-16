# runs/

Every `pace run`, `pace chaos`, `pace ground`, `pace stress` and training command writes one
folder here: `runs/<timestamp>_<name>/` with `config.yaml` (the exact settings),
`manifest.json` (git commit, package versions, platform, seeds, timings) and its outputs.
New runs stay local (the folder is in `.gitignore`).

For the final submission a small, curated set is committed so that anyone who clones the repo
can run every demo and study **without retraining**. The code already points at these paths, so
nothing needs to be moved or configured. Simulation only; the heavy carrier is a hypothetical
robot.

## Trained walkers (PyTorch, about 0.8 MB each)

Each walker grew from the one above it (the `init:` line of its `config.yaml`). Only the final
weights are committed; intermediate checkpoints and rsl_rl logs are not.

| File | Robot | What it is | Used by |
|---|---|---|---|
| `20261114_031506_go1_finetune/go1_finetuned.pt` | Go1, 12.7 kg | Playground's Go1 policy fine-tuned on Quincy patches with 0–40 % load | `pace demo go1-gait`, `leaper-vs-go1` |
| `20261114_190225_go1_finetune/go1_finetuned.pt` | Go1 | heavier-load fine-tune (step in the chain) | init of the next |
| `20261114_193505_go1_finetune/go1_finetuned.pt` | Go1 with Go2 knees | stronger-knee walker | `lineup`, init of the heavy carrier |
| `20261114_195942_go1_finetune/go1_finetuned.pt` | Go1-XL (50 kg class) | scaled Go1 walker | `lineup` |
| `20261115_020022_go1_finetune/go1_finetuned.pt` | heavy carrier | side packs, motor heat model | init of the fall-focused walker |
| `20261115_113954_go1_finetune/go1_finetuned.pt` | heavy carrier | fall-focused walker | `motor-heat`, `lineup` |
| `20261115_221007_go1_finetune/go1_best_it2000.pt` | heavy carrier, cooled knees | blind walker under accurate contact physics | `blind-vs-lidar`, init of the lidar walker |
| `20261116_001412_go1_finetune/go1_lidar_best.pt` | heavy carrier, cooled knees | **the lidar walker** (83 inputs) used in every final result | `pace chaos`, `pace ground`, `pace stress`, `carrier`, most demos |
| `20261204_034342_go1_finetune/go1_finetuned.pt` | heavy carrier | first balance-aware retrain (not swapped in) | `pace compare`, `pace stress --policy` |
| `20261204_035407_go1_finetune/go1_finetuned.pt` | heavy carrier | second balance-aware retrain (stress falls 369 → 301 of 840) | `pace compare`, `pace stress --policy` |

The Playground Go1 policy every walker started from is not stored here: `pace` fetches it at a
pinned commit into `data/external/` and converts it on first use.

## Ground models (`ground_models/`)

| File | What it is | Use |
|---|---|---|
| `ground_adapt_module.pt` | RMA-style 1-D conv estimator of grip and sinkage from the last ~1 s of the robot's own sensing (held-out sinkage R² 0.88, grip R² 0.46) | `pace ground --adapt runs/ground_models/ground_adapt_module.pt` |
| `ground_camera_classifier_v2.pt` | camera ground classifier, 90.6 % right on 6 unseen fields (the default in the final results) | `pace ground-nav trials --classifier runs/ground_models/ground_camera_classifier_v2.pt --adapt ...` |
| `ground_camera_classifier_v1.pt` | first classifier, 80 % | comparison only |

Rebuild them with `uv run pace ground-adapt` and `uv run pace ground-nav classifier`.

## Run records

The other committed run folders hold only `config.yaml`, `manifest.json`, `curve.csv`,
`summary.md` and small result tables, so each number in
[docs/project/STATUS.md](../docs/project/STATUS.md) can be traced to the settings and code
version behind it.
