# reports/figures/

One small PNG per filled data slot, named `slotNN_<name>.png`, for example
`slot23_dataset_summary.png` or `slot65_heldout_vs_baseline.png`. Keep each under ~1 MB.
Every figure must be reproducible by the command listed for its slot in
[docs/project/DECK_MAP.md](../../docs/project/DECK_MAP.md); write that command in the PR that adds it.

| Figure | Command | Needs first |
|---|---|---|
| `slot23_dataset.png` | `uv run pace report dataset` | `pace run` of `payload_check.yaml` and `terrain_walks.yaml` |
| `slide22_load_effect.png` | `uv run pace report load` | the same two runs |
| `jobA_routes.png` | `uv run pace report routes` | `pace run configs/experiments/job_routes.yaml workers=4` |
| `chaos_carrier110.png` | `uv run pace chaos --seeds 10 --workers 4` (copied from its run folder) | the same run (`20261207_061125_chaos`) |
| `pipeline.png` | `uv run pace report pipeline` | nothing |
| `stress_ladder_carrier90.png` | `uv run pace stress --seeds 30 --workers 4` | nothing (run `20261204_074630_stress`) |
| `ground_headline_carrier110.png`, `ground_trials_carrier110.png`, `ground_models.png` | `uv run pace ground --after runs/20261116_001412_go1_finetune/go1_lidar_best.pt --seeds 20 --workers 4` | nothing |
| `ground_adapt_falls_110kg.png` | `uv run pace ground --adapt runs/ground_models/ground_adapt_module.pt --seeds 20 --workers 4` | the shipped adaptation module |
| `ground_nav_trials_110kg.png`, `ground_nav_failsafe_110kg.png`, `ground_terrain_profile_110kg.png` | `uv run pace ground-nav trials --adapt runs/ground_models/ground_adapt_module.pt --classifier runs/ground_models/ground_camera_classifier_v2.pt --first-seed 40 --workers 4` | the shipped camera classifier |

Numbers and run folders for the ground and stress figures: [STATUS.md](../../docs/project/STATUS.md),
sections "Balance view and balance stress test" and "Ground chaos". The final report's
figures are built in [../final/](../final/README.md).

Slots: 23, 30, 31, 38, 39, 40, 48, 49, 56, 57, 65, 66, 71.
