# How we work

## Who owns what

| Area | Owner | Main files |
|---|---|---|
| Simulator, payload, walk logging | Jay | `src/pace/sim/` |
| Stock gait check, gait search (CPG + CMA-ES) | Jay | `src/pace/gait/` |
| SAC walker and load fine-tune | Jay | `src/pace/train/` |
| Terrain from lidar, procedural terrain | Henry | `src/pace/terrain/` |
| Storage, semantic layer | Henry | `src/pace/data/` |
| Fall / energy / speed models | Henry | `src/pace/models/` |
| Route planner | Henry | `src/pace/planner/` |
| Dollar cost, best-fit map | Henry | `src/pace/cost/` |
| Safety guards (keep-outs, load limit, sim-only labels) | both | `src/pace/safety/` |
| Evaluation | both | `src/pace/eval/` |
| Repo, CI, setup, `pace play` | Jay | everything else |

Which deck slides each area feeds: [DECK_MAP.md](../project/DECK_MAP.md). What is next: [ROADMAP.md](../project/ROADMAP.md).

The owner writes the code; the other person reviews it, so both of us understand every part.

## The two hand-offs

The split works because the two halves meet at two fixed points. Change them only in a PR
that both of us approve.

1. **Walk record** (`pace.core.WalkRecord`, deck slide 13): Jay's simulator writes these; Henry's storage
   and models read them. Until real walks exist, Henry can build on fake rows with the same fields.
2. **Terrain tile** (heightfield + features from `pace.terrain`): Henry produces them; Jay's
   simulator walks on them as `pace.sim.heightfield.HeightTile`. Until `load_site` exists,
   `pace play` reads the Quincy tile directly (a `hack:` stand-in, listed in the newest
   handoff in [docs/ai/handoffs/](../ai/handoffs/)).

A third seam is new: a **route** is a list of `(x, y)` world points in meters. Henry's planner
produces it; `pace play --job` follows it. Until `pace.planner` exists,
`pace.play.grid_routes` stands in for it.

## Branches and pull requests

```
jay/<task>  ──PR, 1 review──┐
                            ├──►  dev  ──(milestones only, both approve)──►  main
henry/<task> ──PR, 1 review─┘
```

- **`main`** is the safe, known-good copy. No pushes. It moves only at milestones (progress
  report, final): one `dev` → `main` PR that both of us approve, after that milestone's PRs
  are in `dev` and CI is green.
- **`dev`** is where reviewed work lands. Nobody pushes to it directly. Every change arrives
  through a pull request with at least 1 approving review and green CI.
- **Your own branches**: one per task, prefixed with your name: `jay/payload-mass`,
  `henry/lidar-tiles`. Start them from `dev`, and open the PR against `dev` (not `main`).
- Small PRs (under ~400 lines), each with a test. The other person reviews within a day.
- Merge with "Squash and merge" once CI is green and the review is approved, then delete the branch.

```bash
git switch dev && git pull
git switch -c jay/payload-mass
# ... edit, test ...
git add -A && git commit -m "sim: add payload as torso mass"
git push -u origin jay/payload-mass
gh pr create --base dev --fill   # or open the PR on github.com, base: dev
```

## Sharing what we know

So either of us (or either AI assistant) can pick up any part cold, each idea is explained once
and pointed to from everywhere else:

| Where | What it holds |
|---|---|
| [CONCEPTS.md](../project/CONCEPTS.md) | the idea in plain words, why PACE needs it, code, slides |
| module docstring, `Concept:` paragraph | the same idea, next to the code that implements it |
| master deck speaker notes, `CONCEPT · CODE · STATUS` block | the same idea for whoever presents the slide |
| [STATUS.md](../project/STATUS.md) | the measured numbers and their run folders |
| newest [handoff](../ai/handoffs/) | what changed since the last sync |

When a PR adds or changes an idea, update its CONCEPTS.md row and the module's `Concept:`
paragraph in the same PR, and note it in the handoff so the deck notes get updated too.

## What goes where

| Thing | Where |
|---|---|
| Code, tests, configs, small docs | git |
| Lidar tiles, walk logs, trained weights, videos | team Drive (link in `data/README.md`) |
| Exploration | `notebooks/NN_initials_topic.ipynb`, outputs cleared |
| Decisions and open questions | GitHub Issues (or the Drive team board) |

## Results we can trust

- Every run reads a config file and a seed; the run folder in `runs/` saves both.
- A number goes into the report only if a command in this repo reproduces it.
- Sim results are labelled "simulation only".
