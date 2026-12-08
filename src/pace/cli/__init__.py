"""Command-line entry point: ``uv run pace --help``.

One module per area; each adds its commands to the shared ``app``:

- ``tools.py``  version, doctor, play, run (any experiment YAML)
- ``gait.py``   gait-check (ADAPT: the stock trot and, later, gait search)
- ``sim.py``    walk-log, walk-terrain (BUILD: the walk table)
- ``report.py`` report load (figures from the walk table)

Add a new area as ``pace/cli/<area>.py`` and import it below.
"""

from pace.cli import chaos, gait, ground, report, sim, tools  # noqa: F401  (registers the commands)
from pace.cli.app import app

__all__ = ["app"]
