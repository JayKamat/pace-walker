import pytest

from pace.sim import arcrl


def pytest_collection_modifyitems(config, items):
    if arcrl.is_available():
        return
    skip = pytest.mark.skip(reason="MuJoCo / ARC-RL not installed (uv sync --all-extras)")
    for item in items:
        if "sim" in item.keywords:
            item.add_marker(skip)
