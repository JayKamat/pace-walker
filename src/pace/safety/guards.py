"""Safety guards (deck slides 58-60), tested like any other code.

TODO (both): implement and test.
"""

from __future__ import annotations


def check_route(route, keepouts) -> None:
    """Raise ValueError if any route cell is inside a keep-out zone (slide 59)."""
    raise NotImplementedError("pace.safety.guards.check_route")


def check_load(load_frac: float, max_load_frac: float = 0.4) -> None:
    """Refuse a load above the robot's limit with a clear error (slide 14)."""
    raise NotImplementedError("pace.safety.guards.check_load")
