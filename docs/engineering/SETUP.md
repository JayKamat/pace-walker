# PACE setup: get the same setup as Jay

About 15 minutes, mostly downloads. When you're done, `pace doctor` says "All good.", all
tests pass, and you can drive the robot in a window. Questions: ask Jay.

## 1. Install the tools (once)

| Tool | Mac | Windows |
|---|---|---|
| git | `xcode-select --install` | [git-scm.com](https://git-scm.com/download/win) |
| uv (Python manager) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| GitHub access | [GitHub Desktop](https://desktop.github.com), or `brew install gh` then `gh auth login` | GitHub Desktop, or `winget install GitHub.cli` then `gh auth login` |
| Editor | VS Code (it offers the Python, Jupyter and Ruff extensions when you open the repo) | same |

You don't install Python yourself: uv downloads Python 3.12 for this repo only.
Close and reopen the terminal after installing uv.

## 2. Get the code

The repo is public: anyone can clone it.

**With GitHub Desktop:** File → Clone repository → `JayKamat/pace-walker`. Then open a
terminal in that folder (Repository → Open in Terminal) and run
`git submodule update --init` if `third_party/ARC_RL` is empty.

**Or in a terminal:**

```bash
git clone --recurse-submodules https://github.com/JayKamat/pace-walker.git
cd pace-walker
git submodule update --init    # robot code (ARC-RL) at the pinned commit; rerun after a branch switch
```

## 3. Install and check

Mac / Linux, one command:

```bash
./scripts/setup.sh
```

Windows (PowerShell), one command:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Both run these:

```bash
uv sync --all-extras          # .venv with Python 3.12 and the exact package versions in uv.lock
uv run pre-commit install     # lint check before every commit
uv run pace doctor            # must end with "All good."
uv run pytest                 # all pass; contract tests show as "xfailed" (not built yet)
```

## 4. See it work

```bash
uv run pace play                       # drive the robot live: arrows steer and change speed,
                                       # 6 payload, 7 shove, 8 leg loss, 9 reset, Space pause
uv run pace gait-check --video         # measure the stock trot -> runs/<time>_gait_check/
uv run pace walk-log --workers 4       # 45 walks -> data/processed/walks/site=flat/
```

On a Mac, `pace play` restarts itself under `mjpython` (MuJoCo's viewer needs it); that's normal.
On Windows, before `pace film` or `pace compare` set `$env:MUJOCO_GL="glfw"` (they default to
`egl`, which is Linux only). Windows step by step, every robot and every demo:
[RUNNING.md](RUNNING.md). End-to-end
check of a clone: `./scripts/reproduce.sh` (Windows: `scripts\reproduce.ps1`).

## 5. Your AI assistant

Point your assistant (Claude Code, Codex, Copilot, Cursor, ...) at **`AGENTS.md`** in the repo
root. It holds the project context, who owns what, and the rules: never push to `main` or
`dev`, work on `henry/<task>` branches, commit messages like `feat : Add tile features`,
everything labelled "simulation only". Claude Code reads it automatically through `CLAUDE.md`,
and `.claude/settings.json` blocks pushes to main/dev, force-pushes and merges.
Put personal preferences in `CLAUDE.local.md` (not committed).

## 6. How we work

1. `git switch dev && git pull`, then `git switch -c henry/<task>`.
2. Code + tests. Before committing: `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`.
3. Commit with `type : Summary` (see [COMMITS.md](../process/COMMITS.md)), push your branch.
4. Open a PR into `dev`; the other person reviews; squash-merge when CI is green.

Which code is yours and what's next: [WORKFLOW.md](../process/WORKFLOW.md), [DECK_MAP.md](../project/DECK_MAP.md),
[ROADMAP.md](../project/ROADMAP.md). The walk table you'll read is `WalkRecord` in
`src/pace/core/types.py`; fields are explained in [DATA_DICTIONARY.md](DATA_DICTIONARY.md).
How the code fits together (layers, registry, configs, runs): [ARCHITECTURE.md](ARCHITECTURE.md).

## Everyday commands

```bash
git pull && uv sync --all-extras    # after pulling: picks up new packages from uv.lock
uv run pytest -m "not sim"          # fast tests without MuJoCo
uv run pace --help                  # every pipeline command
uv run pace run configs/experiments/walk_log.yaml workers=4   # run an experiment YAML
uv add <package>                    # new dependency; commit pyproject.toml AND uv.lock
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `pace doctor`: ARC-RL missing | `git submodule update --init` |
| `uv: command not found` | reopen the terminal, or add `~/.local/bin` to PATH |
| `pace play` on Mac: "requires mjpython" | run it via `uv run pace play`, not `python` directly |
| Video error "MUJOCO_GL must be one of glfw, egl, osmesa" | Mac: `export MUJOCO_GL=glfw`; Windows: `$env:MUJOCO_GL="glfw"`; Linux server: `egl` |
| PowerShell: "running scripts is disabled" | run the `.ps1` with `powershell -ExecutionPolicy Bypass -File ...` |
| ARC-RL's own `main.py` crashes with "MUJOCO_GL: egl" on Mac | prefix it with `DISPLAY=:0 WANDB_MODE=disabled` |
| `git push` asks for a username | sign in with GitHub Desktop or `gh auth login` |
| Packages out of date after a pull | `uv sync --all-extras` |

Apple Silicon is fully supported (native arm64 wheels, no Rosetta).
