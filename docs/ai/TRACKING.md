# Tracking

How we plan, track and hand off work, so both of us and both of our AI assistants read the
same plan. The science plan is [ROADMAP.md](../project/ROADMAP.md); this page is how the work moves.

## Where the plan lives

| What | Where |
|---|---|
| Task board (source of truth) | GitHub Project "PACE production board" (`users/JayKamat/projects/1`) |
| Tasks | GitHub Issues #3–#15, one per task, with numbered steps |
| Deliverables | Issues D1 (#16, progress report) and D2 (#17, final talk + report) |
| AI usage log | GitHub Project "AI usage log" (`users/JayKamat/projects/2`) |

## Sprints and deliverables

Three 2-week sprints. Each ends in a delivery.

| Sprint | Ends with | Tasks |
|---|---|---|
| 1 | D1: progress report | 1.1 – 1.7 |
| 2 | Planner + cost per job on 3–4 sites | 2.1 – 2.3 |
| 3 | D2: final talk + report | 3.1 – 3.3 |

Keep tasks big (a few days each) and put the detail in numbered steps inside the issue.
Don't split a step into its own issue unless it needs its own owner or review.

## IDs

`Sprint.Task.Step`: `1.5.2` is Sprint 1, task 5, step 2. Deliverables are `D1`, `D2`, and
their rubric lines `D1.a`, `D1.b`, ...

- **Issue title:** `[1.5 · DAT] Phase 1 checkpoint: 1,000 walks + report figures`
- **Issue header:** ID · vertical · sprint · deliverable, then start, due, owner, output,
  *Depends on*, *Feeds*.
- **Steps:** a checklist, each line starting with its ID (`**1.5.1** ...`).
- **Branch:** `<person>/<task id>-<topic>`, e.g. `jay/1.1-payload-mass`.
- **Commit:** `type : Short summary (1.1.1)`, see [COMMITS.md](../process/COMMITS.md).
- **PR:** title starts with the ID; body says `Closes #<issue>` when the last step is done,
  otherwise `Part of #<issue>` and which steps it ticks.

## Verticals

| Code | Area | Code paths |
|---|---|---|
| SIM | simulator, gait, training | `src/pace/sim/`, `src/pace/gait/`, `src/pace/train/` |
| TER | terrain | `src/pace/terrain/` |
| DAT | walk table, semantic layer, figures | `src/pace/data/`, `reports/figures/` |
| MOD | fall / energy / speed models | `src/pace/models/` |
| PLN | route planner | `src/pace/planner/` |
| CST | dollar cost | `src/pace/cost/`, `configs/prices.yaml` |
| SAF | safety guards, evaluation | `src/pace/safety/`, `src/pace/eval/` |
| OPS | CI, Docker, CLI, configs, release | `.github/`, `Dockerfile`, `src/pace/cli/`, `configs/` |
| DOC | reports, slides, docs | `reports/`, `docs/`, `README.md` |
| DEP | deployment study (ONNX, game engine, real robot) | `docs/` notes for now |

## Board columns

Backlog → To Do → In Progress → In Review → QA / Playtest → Done, plus Blocked.

- **In Review:** a PR is open.
- **QA / Playtest:** merged, and the result is being checked in sim (videos, `pace play`,
  re-run from a clean checkout).
- **Done:** every step ticked, numbers in [STATUS.md](../project/STATUS.md), figure in `reports/figures/`
  if the task has a data slot.

## AI usage log

After each AI session, add one row to the AI usage log project: person, tool, session,
task IDs, tokens (or minutes if the tool shows no tokens), and a one-line achievement.
Session habits are in [TOKEN_RULES.md](TOKEN_RULES.md).
