# Setup

Same steps on both laptops. Takes about 10 minutes, most of it downloading packages.

## 1. Tools (once per laptop)

| Tool | Mac | Windows |
|---|---|---|
| git | `xcode-select --install` | [git-scm.com](https://git-scm.com/download/win) |
| uv | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| VS Code | extensions: Python, Jupyter, Ruff (VS Code offers them when you open the repo) | same |
| GitHub login | `gh auth login` (`brew install gh`) or a personal access token | same, or GitHub Desktop |

You do not need to install Python yourself: uv downloads Python 3.12 for this repo.

## 2. Get the code

```bash
git clone --recurse-submodules https://github.com/<owner>/pace-walker.git
cd pace-walker
```

`--recurse-submodules` also downloads ARC-RL (the robot) into `third_party/ARC_RL` at the exact
commit we use. If you forgot it: `git submodule update --init`.

## 3. Install

Mac / Linux: `./scripts/setup.sh` (does everything below).

By hand (any OS):

```bash
uv sync --all-extras        # creates .venv with Python 3.12 and the exact versions in uv.lock
uv run pre-commit install   # runs the linter before each commit
uv run pace doctor          # should end with "All good."
uv run pytest               # all tests should pass
```

Only need the data/model side (no robot)? `uv sync --extra terrain` is enough; sim tests are
skipped automatically.

## 4. VS Code

Open the `pace-walker` folder. Command Palette, "Python: Select Interpreter", pick `.venv`.
The Testing panel then shows every test. For notebooks, pick the `.venv` kernel.

## 5. Everyday commands

```bash
git pull                     # get the other person's merged work
uv sync --all-extras         # after a pull that changed pyproject.toml or uv.lock
uv run pytest                # all tests
uv run pytest -m "not sim"   # skip the MuJoCo tests (faster)
uv run ruff check --fix . && uv run ruff format .
uv run pace --help           # pipeline commands
uv add <package>             # add a dependency (updates pyproject.toml and uv.lock; commit both)
```

## Troubleshooting

- `pace doctor` says ARC-RL missing: `git submodule update --init`.
- MuJoCo window errors on a server: `export MUJOCO_GL=disable` (or `egl`).
- `uv sync` changed nothing after a pull: someone forgot to commit `uv.lock`.
- Apple Silicon: everything here has native arm64 wheels; no Rosetta needed.
