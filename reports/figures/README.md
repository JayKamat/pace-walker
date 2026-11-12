# reports/figures/

One small PNG per filled data slot, named `slotNN_<name>.png`, for example
`slot23_dataset_summary.png` or `slot65_heldout_vs_baseline.png`. Keep each under ~1 MB.
Every figure must be reproducible by the command listed for its slot in
[docs/project/DECK_MAP.md](../../docs/project/DECK_MAP.md); write that command in the PR that adds it.

Other figures: `slide22_load_effect.png` (`uv run pace report load`, after
`payload_check.yaml` and `terrain_walks.yaml`).

Slots: 23, 30, 31, 38, 39, 40, 48, 49, 56, 57, 65, 66, 71.
