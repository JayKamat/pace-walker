import importlib

import pace

SUBPACKAGES = [
    "core",
    "terrain",
    "sim",
    "gait",
    "train",
    "data",
    "models",
    "planner",
    "cost",
    "safety",
    "eval",
]


def test_version():
    assert pace.__version__.count(".") == 2


def test_every_stage_imports():
    for name in SUBPACKAGES:
        importlib.import_module(f"pace.{name}")


def test_cli_version():
    from typer.testing import CliRunner

    from pace.cli import app

    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert pace.__version__ in result.stdout
