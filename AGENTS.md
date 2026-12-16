# AGENTS.md: shared context for AI assistants

Read this first. Jay and Henry each work with an AI assistant (today: Jay with Claude Code,
Henry with a GPT-based agent; Codex, Copilot or Cursor work the same way). This file is the one
set of rules every assistant follows, whatever the tool. `CLAUDE.md` imports it; other tools
read it directly. Tool-specific notes go in that tool's own file (`CLAUDE.md`, ...), never new
rules. Change this file only in a PR both of us approve.

## The project

**PACE: Payload-Aware, Cost-Efficient Walking over real terrain.** CS 5130 final project
(Northeastern, Fall 2026), Theme 4 "Reasoning, Search & Decision Systems": path-finding under
uncertainty. Jagannath (Jay) Kamat and Henry Mitrano. A four-legged robot (ARC-RL Leaper in
MuJoCo) learns to carry a load over real rough terrain, plans routes that keep it on its
feet, and prices each job in dollars.

How and where should a legged robot walk with a load so each job costs the least, and when
is walking the best fit at all? One currency ties it together:
`cost in $ = energy + time + C_fall × (−ln P(no fall))`.

Pipeline: real lidar terrain → simulated walks (ARC-RL Leaper in MuJoCo, with payload) →
walk table (Parquet + DuckDB) → fall / energy / speed models → A* route planner over
(tile, 8 headings) → cost per job → held-out site evaluation.

The plan is the 81-slide **master deck** (not in this repo; Jay and Henry have it).
[docs/project/DECK_MAP.md](docs/project/DECK_MAP.md) maps every deck section, slide and data slot to code here.
[docs/project/ROADMAP.md](docs/project/ROADMAP.md) is the phase checklist. Start with those two;
[docs/engineering/ARCHITECTURE.md](docs/engineering/ARCHITECTURE.md) explains how the code fits together.

## Keeping two assistants in sync

Both assistants work on the same repo from different machines and never see each other's chat.
Everything one needs from the other has to be in git.

**Where the truth is, in reading order**

1. `AGENTS.md` (this file): rules.
2. [docs/project/STATUS.md](docs/project/STATUS.md): what works, measured numbers, open items.
3. The newest file in [docs/ai/handoffs/](docs/ai/handoffs/): what changed since the last
   sync, open PRs, stand-ins to replace, next steps for each person.
4. The task's GitHub issue ([docs/ai/TRACKING.md](docs/ai/TRACKING.md)).

**Starting a session:** `git fetch origin`, then read `git log --oneline origin/dev -15`, the
newest handoff and `gh pr list` before writing code. If the other person has an open PR that
touches your files, tell your human before editing them.

**Ending a block of work the other person depends on:** update STATUS.md in the same PR, and
add a handoff `docs/ai/handoffs/YYYY-MM-DD_<from>_to_<to>.md` (format in that folder's README).
Keep it short: what landed (PR numbers), numbers with their status label, how to run it, what
is a stand-in, and the next step for each person.

**The seams between the two halves** (change only in a PR both approve):
`pace.core.WalkRecord` (sim → walk table); `pace.sim.heightfield.HeightTile` (terrain → sim:
`z[row, col]` in meters, row 0 = south, x east, y north); a route as a list of `(x, y)` world
points in meters (planner → `pace play` route following).

**Stand-ins:** when one person needs the other's unfinished module, they may add a small
stand-in in their own area, marked `hack:` with the module it waits for. The owner later
implements the real module and switches the call site; nobody extends a stand-in. The current
stand-ins are listed in the newest handoff.

## Where things are

| Path | What |
|---|---|
| `src/pace/` | the package, one subpackage per pipeline stage (see README "Pipeline") |
| `src/pace/core/` | shared types (`WalkRecord`, `TileGrid`, `Route`, ...) and interfaces; the contracts between stages |
| `src/pace/registry.py` | name → factory registries for robots, walkers, terrains, planners |
| `configs/experiments/` | experiment YAMLs for `pace run`; every run writes `runs/<timestamp>_<name>/` |
| `configs/metrics.yaml` | one definition per metric (fall, energy, CoT, cost per job, split) |
| `tests/test_contracts.py` | first test for each module contract, `xfail` until implemented |
| `third_party/ARC_RL` | robot + envs, git submodule pinned at `abca8c8`. **Never edit it.** |
| `prototypes/` | Oct 7 / Oct 19 experiments. Reference only, never edit, not linted |
| `docs/engineering/DATA_DICTIONARY.md` | every logged field of the stock gait, observation layout, reward terms |
| `reports/` | progress report, final talk/report, `figures/slotNN_<name>.png` for deck data slots |
| `data/`, `runs/` | local outputs, gitignored; share big files via the team Drive |
| `docs/` | `ai/`, `project/`, `engineering/`, `process/`; index in [docs/README.md](docs/README.md) |
| `docs/ai/handoffs/` | dated Jay ↔ Henry handoffs; the newest is the current sync point |
| `data/interim/<site>/` | local outputs of site studies (videos, batches, scripts) with a README index; gitignored, shared via the team Drive |

## Owners

Jay: `sim`, `gait`, `train`, `play`, repo/CI/setup. Henry: `terrain`, `data`, `models`,
`planner`, `cost`. Both: `safety`, `eval`. The owner writes the code; the other reviews.
Stubs say `TODO (<owner>)`; do not implement someone else's stub without asking them.

## Commands

```bash
uv sync --all-extras          # install (Python 3.12, exact versions from uv.lock)
uv run pace doctor            # setup check, must end with "All good."
uv run pytest                 # all tests; -m "not sim" skips MuJoCo tests
uv run ruff check . && uv run ruff format --check .
uv run pace gait-check [--video] [--log-steps]   # measure the stock trot
uv run pace walk-log          # 45 flat-ground walks -> data/processed/walks/site=flat/
uv run pace walk-terrain --workers 4   # 1,440 walks on made-up height tiles -> site=synth/
uv run pace report load       # reports/figures/slide22_load_effect.png from the walk table
uv run pace run configs/experiments/walk_log.yaml workers=4   # any experiment YAML
uv run pace -v <command> --workers 4   # -v logs more; --workers runs in parallel
uv run pace play              # drive the robot live (macOS re-launches under mjpython)
uv run pace play --robot leaper_phys --terrain quincy   # a real lidar patch
uv run pace play --robot leaper_phys --job A --route least_cost --terrain-gait
                              # follow a planned route (also --route shortest, --balance)
uv add <pkg>                  # add a dependency; commit pyproject.toml AND uv.lock
# ARC-RL's own SAC training (run from repo root; the DISPLAY/WANDB prefix is for macOS):
DISPLAY=:0 WANDB_MODE=disabled MUJOCO_GL=disable PYTHONPATH=third_party/ARC_RL \
  uv run python third_party/ARC_RL/main.py --algo sac --env leaper --checkpoint-dir runs/sac
```

## Rules for assistants

**Git**
- Never commit or push to `main` or `dev`. Work on `<person>/<task>` branches
  (`jay/...`, `henry/...`), and commit only on the branch the human named.
- Never merge, rebase, reset, force-push or amend shared history. Never open or merge a PR
  unless the human asks. The human reviews, pushes and opens the PR into `dev`.
- If unsure whether you may commit, stage with `git add` and ask.

**Commit messages:** `type : Short imperative summary` (space before the colon). Types:
feat, fix, hack (temporary workaround), docs, test, build (deps, pyproject, uv.lock), ci,
refactor, perf, chore. Details: [docs/process/COMMITS.md](docs/process/COMMITS.md).

**Code**
- Python 3.12, `uv` only (no pip, no conda). Ruff line length 100. Tests for every function;
  sim tests get `@pytest.mark.sim`.
- Before saying "done": `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`,
  `uv run pace doctor`.
- Keep the stock ARC-RL Leaper and its CPG trot unchanged unless the humans decide otherwise.
  Load = extra torso mass (`pace.sim.leaper.make_env(payload_frac)`, body index 1).
- Metrics come from `configs/metrics.yaml`; don't invent a second definition.
- Follow [docs/engineering/ARCHITECTURE.md](docs/engineering/ARCHITECTURE.md): section packages talk through
  `pace.core` types, never import each other sideways (`tests/unit/test_layering.py` checks).
  New robots, walkers, terrains or planners go through `pace.registry`; new experiments
  get a config dataclass, a runner and a YAML; every run writes a run folder via `pace.runs`.
- Tests go in `tests/unit` (no MuJoCo), `tests/sim` (`@pytest.mark.sim`) or `tests/contracts`.

**Results**
- Every result is **simulation only**; say so on every figure and number.
- The stock Leaper weighs 0.22 kg with 150 N·m motors and heavy joints: payload barely
  changes it, and absolute energy / CoT are meaningless. Report ratios and comparisons only.
  For payload questions use robot `leaper_phys` (15 kg, 80 N·m motors, boxed payload).
- Never put a future result in docs or the deck. Unproduced results are data slots.
- Label status like the deck: VERIFIED (our run), PRELIMINARY, PROPOSED, ILLUSTRATIVE,
  ESTIMATE, TOY EXAMPLE.
- The held-out test site (`configs/sites.yaml`, `split: test`) is read only at the very end.

**Writing submitted docs** (reports, slides, README)
- Plain language. Frame PACE by its own strengths and researched use cases. Drones and other
  approaches are complementary, never "they can't, so use ours".
- No team roles and no calendar dates in submitted docs (phase order only).
- No invented numbers or citations: every number comes from a command in this repo or a
  cited source. Never commit `data/` or `runs/`.
- Owners write their module's science; an assistant explains, reviews and tests. Both of us
  must be able to explain every part.

**macOS quirks:** gymnasium video needs `MUJOCO_GL=glfw` (the gait-check harness sets it);
the live viewer needs `mjpython` (`pace play` handles it); ARC-RL's own `main.py` needs
`DISPLAY=:0 WANDB_MODE=disabled` on a Mac.

## Tracking and token use

Work is tracked as numbered GitHub issues (`Sprint.Task.Step`, e.g. `1.5.2`) on the project
board: [docs/ai/TRACKING.md](docs/ai/TRACKING.md). Keep sessions lean and in sync:
[docs/ai/TOKEN_RULES.md](docs/ai/TOKEN_RULES.md).

## Current state

See [docs/project/STATUS.md](docs/project/STATUS.md) (what works, measured numbers, open items),
[docs/project/ROADMAP.md](docs/project/ROADMAP.md) (what's next) and the newest handoff in
[docs/ai/handoffs/](docs/ai/handoffs/) (the latest sync between Jay and Henry).
