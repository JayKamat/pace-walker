"""Enforce the dependency rule in docs/engineering/ARCHITECTURE.md.

Section packages depend only on the shared core (and the simulator for walk runners), never on
each other sideways or backwards.
"""

import ast
from pathlib import Path

import pace

SRC = Path(pace.__file__).parent
INFRA = {"core", "paths", "config", "registry", "parallel", "runs"}

# section package -> other pace modules it may import (besides itself)
ALLOWED = {
    "core": set(),
    "terrain": {"core", "paths", "config"},
    "sim": {"core", "paths", "config", "registry", "parallel"},
    "gait": {"core", "sim", "paths", "config", "registry", "parallel", "runs"},
    "train": {"core", "sim", "paths", "config", "registry", "parallel", "runs"},
    "data": {"core", "paths", "config"},
    "models": {"core", "paths", "config"},
    "planner": {"core", "paths", "config", "registry"},
    "cost": {"core", "paths", "config"},
    "safety": {"core", "config"},
    # eval runs the whole pipeline, so it may use every section
    "eval": INFRA
    | {"terrain", "sim", "gait", "train", "data", "models", "planner", "cost", "safety"},
    # infrastructure: only core and each other (registry imports sim lazily, inside factories)
    "paths": set(),
    "config": {"paths", "registry"},
    "parallel": set(),
    "runs": {"paths"},
}


def _pace_imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pace."):
            out.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("pace."):
                    out.add(a.name.split(".")[1])
    return out


def _owner(path: Path) -> str:
    rel = path.relative_to(SRC)
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def test_section_packages_only_import_what_they_may():
    bad = []
    for path in SRC.rglob("*.py"):
        owner = _owner(path)
        if owner not in ALLOWED:
            continue  # app layer: cli, experiments, play, doctor, registry, __init__, __main__
        for dep in _pace_imports(path) - {owner} - ALLOWED[owner]:
            bad.append(f"{path.relative_to(SRC)} imports pace.{dep}")
    assert not bad, "dependency rule broken (docs/engineering/ARCHITECTURE.md):\n" + "\n".join(bad)


def test_every_section_has_a_rule():
    packages = {p.name for p in SRC.iterdir() if (p / "__init__.py").exists()} - {"cli"}
    assert packages <= set(ALLOWED), f"add a rule for: {packages - set(ALLOWED)}"
