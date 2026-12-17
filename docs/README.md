# Docs

New here? Read the main [README](../README.md) (what PACE is, results, quick start, how to
reproduce each number), then [engineering/SETUP.md](engineering/SETUP.md). The final report
and talk are in [../reports/final/](../reports/final/). Contributors and AI assistants start
with [../AGENTS.md](../AGENTS.md), the shared rules.

| Folder | Doc | What it covers |
|---|---|---|
| `ai/` | [TRACKING.md](ai/TRACKING.md) | Board, sprints, task IDs, verticals, columns, usage log |
| `ai/` | [TOKEN_RULES.md](ai/TOKEN_RULES.md) | How assistants keep sessions short and in sync |
| `ai/` | [handoffs/](ai/handoffs/) | Dated Jay ↔ Henry handoffs; the newest is the current sync point |
| `project/` | [CONCEPTS.md](project/CONCEPTS.md) | Core ideas per stage: what, why, code, slides; research question |
| `project/` | [ROADMAP.md](project/ROADMAP.md) | Phase checklist |
| `project/` | [STATUS.md](project/STATUS.md) | What works today, measured numbers, open items |
| `project/` | [DECK_MAP.md](project/DECK_MAP.md) | Master deck sections and data slots → code |
| `engineering/` | [SETUP.md](engineering/SETUP.md) | Install, `pace doctor`, first run |
| `engineering/` | [RUNNING.md](engineering/RUNNING.md) | Commands per OS, robot, demo, study; index of helper scripts; one-command reproduce |
| `engineering/` | [ARCHITECTURE.md](engineering/ARCHITECTURE.md) | Layers, registry, configs, runs, scaling, deploying |
| `engineering/` | [DATA_DICTIONARY.md](engineering/DATA_DICTIONARY.md) | Every logged field, observation layout, reward terms |
| `engineering/` | [GROUND_CHAOS.md](engineering/GROUND_CHAOS.md) | Obstacles and mixed ground: sensing, models, planning, results |
| `../data/` | [data/README.md](../data/README.md) | What data ships in git, how to rebuild the rest, study scripts |
| `../runs/` | [runs/README.md](../runs/README.md) | Shipped walker and ground models, which demo uses which |
| `../reports/` | [reports/README.md](../reports/README.md) | Progress report, final report and talk, figures |
| `media/` | [media/README.md](media/README.md) | README animations; the full films, talk and report are in the final-submission release |
| `process/` | [WORKFLOW.md](process/WORKFLOW.md) | Owners, hand-offs, branches and PRs |
| `process/` | [COMMITS.md](process/COMMITS.md) | Commit message format |

A new doc goes in the folder that fits and gets a row here. Update an existing doc before
writing a new one.
