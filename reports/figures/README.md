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
| `chaos_carrier110.png` | `uv run pace chaos --seeds 10 --workers 4` (copied from its run folder) | the same run (`20261207_045650_chaos`) |
| `pipeline.png` | `uv run pace report pipeline` | nothing |

Slots: 23, 30, 31, 38, 39, 40, 48, 49, 56, 57, 65, 66, 71.
