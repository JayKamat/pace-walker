#!/usr/bin/env bash
# One-time setup after cloning (macOS / Linux). Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv >/dev/null || { echo "Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

git submodule update --init --recursive        # ARC-RL robot code at the pinned commit
[ -f uv.lock ] || uv lock                       # only the very first time, before uv.lock is committed
uv sync --all-extras                            # Python 3.12 + all packages into .venv
uv run pre-commit install                       # lint on every commit
uv run pace doctor
uv run pytest -q
echo "Setup done. In VS Code: Python: Select Interpreter -> .venv"
