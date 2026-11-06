"""PACE: Payload-Aware, Cost-Efficient Walking over real terrain.

Pipeline (one subpackage per stage; deck section in brackets, see docs/project/DECK_MAP.md):

    terrain, sim [BUILD] -> gait, train [ADAPT] -> data, models [LEARN]
      -> planner [OPTIMIZE] -> cost [COST] -> safety [SAFETY] -> eval [TEST]
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pace")  # single source: pyproject.toml
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0+local"
