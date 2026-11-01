"""Find and import the ARC-RL checkout (a git submodule at third_party/ARC_RL).

ARC-RL ships its code as a top-level package called ``src``, so we add the checkout
to ``sys.path`` instead of pip-installing it. Set ``ARC_RL_PATH`` to use another copy.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

from pace.paths import REPO_ROOT

DEFAULT_PATH = REPO_ROOT / "third_party" / "ARC_RL"


def arc_rl_path() -> Path:
    return Path(os.environ.get("ARC_RL_PATH", DEFAULT_PATH)).expanduser()


def is_available() -> bool:
    """True if the checkout exists and MuJoCo + Gymnasium import."""
    if not (arc_rl_path() / "src" / "envs" / "__init__.py").exists():
        return False
    try:
        importlib.import_module("mujoco")
        importlib.import_module("gymnasium")
    except ImportError:
        return False
    return True


def register_envs() -> None:
    """Register Leaper-v1, Bastion-v1, Queen-v1 and Tick-v1 with Gymnasium."""
    path = arc_rl_path()
    if not (path / "src").exists():
        raise RuntimeError(
            f"ARC-RL not found at {path}. Run `git submodule update --init` or set ARC_RL_PATH."
        )
    os.environ.setdefault("MUJOCO_GL", "disable")  # no window needed for training
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    importlib.import_module("src.envs")


def cpg_controller_class(robot: str = "leaper"):
    """ARC-RL's scripted CPG controller class for ``robot`` (only the Leaper is used today)."""
    register_envs()
    module = importlib.import_module(f"src.controllers.cpg_controller_{robot}")
    return getattr(module, f"ScriptedCPGController{robot.capitalize()}")
