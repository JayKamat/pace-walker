# Commit messages

Format: `type : Short imperative summary`, with a space on both sides of the colon.

- Imperative ("Add", not "Added"), under ~72 characters.
- Optional body after a blank line: why, not how.

| Type | Use it for | Example |
|---|---|---|
| `feat` | a new feature | `feat : Add pace gait-check harness and CLI` |
| `fix` | a bug fix | `fix : Use torso body name instead of index` |
| `hack` | a temporary workaround to revisit later | `hack : Force glfw for gait videos on macOS` |
| `docs` | documentation only | `docs : Add data dictionary for the stock gait log` |
| `test` | adding or fixing tests | `test : Cover gait-check rows and per-step log` |
| `build` | dependencies, `pyproject.toml`, `uv.lock` | `build : Add packages ARC-RL scripts need` |
| `ci` | GitHub Actions and other CI config | `ci : Run checks on pull requests into dev` |
| `refactor` | restructuring with no behaviour change | `refactor : Merge permissions` |
| `perf` | a speed or memory improvement | `perf : Skip contact scan when not logging` |
| `chore` | upkeep that fits nowhere else | `chore : Bump ARC-RL submodule` |

## Who commits where

- Claude commits and pushes only on the `jay/<task>` branch Jay allowed for that task.
  Otherwise it edits and stages, and Jay commits.
- Claude never commits to `dev` or `main`, and never merges, force-pushes, rebases or
  resets shared history.
- Jay (or Henry, for `henry/` branches) reviews, opens the pull request into `dev`, and merges.
