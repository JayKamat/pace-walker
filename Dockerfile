# Headless Linux image for long runs on a cloud machine (SAC training, big walk batches).
# Build from the repo root AFTER `git submodule update --init` (the image copies third_party/):
#   docker build -t pace .
#   docker run --rm -v "$PWD/runs:/app/runs" -v "$PWD/data:/app/data" pace \
#       pace walk-log --workers 8
# Untested so far: Docker is not installed on the machine that wrote it.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# OpenGL libraries so MuJoCo imports; rendering stays off unless MUJOCO_GL is changed
# (egl needs a GPU driver, osmesa renders on the CPU).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libosmesa6 git \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy MUJOCO_GL=disable PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first (cached layer), then the code.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --all-extras --no-install-project --no-dev
COPY . .
RUN test -f third_party/ARC_RL/src/envs/__init__.py \
        || { echo "run 'git submodule update --init' before docker build"; exit 1; } \
    && uv sync --frozen --all-extras --no-dev

ENV PATH="/app/.venv/bin:$PATH"
CMD ["pace", "--help"]
