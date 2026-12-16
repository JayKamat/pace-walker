# 2026-12-16 Jay → Henry: final submission

## Summary

The final report (4 pages) and talk (7 slides) are in `reports/final/`. The README is now a
reproduction guide, and the walkers, ground models, walk table, Quincy lidar window and study
results a fresh clone needs are in git. No code behavior changed in this block.

## What landed

- `jay/final-submission` → `dev`: report, talk PDF, results chart script, README, docs, shipped
  walkers and data. It sits on top of `jay/ground-chaos` (ground estimator, terrain-aware
  walking, curated job A), so that work comes in with it.
- `dev` → `main`: so `main` is the submitted state.
- `henry` (baseline gait and payload experiments, Intel macOS pins) is left for us to decide
  together: its `pyproject.toml` / `uv.lock` changes would change everyone's install.

## Numbers

Simulation only, PRELIMINARY unless STATUS.md says otherwise. All headline numbers, with run
folders, are in [STATUS.md](../../project/STATUS.md); the report copies them.

## How to run it

```bash
git clone --recurse-submodules https://github.com/JayKamat/pace-walker.git && cd pace-walker
uv sync --all-extras && uv run pace doctor
uv run pytest
uv run pace demo --check          # every demo's walker and data present
uv run pace demo carrier          # 110 kg lidar carrier on job A
uv run python reports/final/make_figures.py
```

## Seams and stand-ins

Unchanged: `pace.play` still uses the stand-in Quincy read and route planner (`hack:`), and the
`pace.terrain`, `pace.data`, `pace.models`, `pace.planner`, `pace.cost`, `pace.safety` and
`pace.eval` interfaces are stubs with `xfail` contract tests. The working planner and cost model
are the study scripts in `data/interim/cost/scripts/`.

## Next steps

- Jay: merge the PRs, then delete the old branches listed in the PR.
- Henry: confirm the contributions paragraph in the report; decide on the `henry` branch.

## Open questions

- Keep the `henry` branch's dependency pins, or move the baseline experiments over without them?

## Gotchas

- `runs/` and `data/` are gitignored; the shipped files were added with `git add -f`. Add new
  ones the same way and keep each file small (the largest shipped file is under 9 MB).
- The talk's `.pptx` export is 98 MB, so only the PDF is in git.
