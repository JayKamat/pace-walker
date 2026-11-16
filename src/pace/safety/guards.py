"""Safety guards (deck slides 58-60), tested like any other code.

TODO (both): implement and test.

Concept: safety is a constraint, not a price. A keep-out or an unknown tile is refused, never
priced, so no dollar saving can buy a risky route. This is also the project's ethics
mitigation (over-reliance on sim results). Deck slides 58-60; docs/project/CONCEPTS.md#test.
"""

from __future__ import annotations


def check_route(route, keepouts) -> None:
    """Raise ValueError if any route cell is inside a keep-out zone (slide 59)."""
    raise NotImplementedError("pace.safety.guards.check_route")


def check_load(load_frac: float, max_load_frac: float = 0.4) -> None:
    """Refuse a load above the robot's limit with a clear error (slide 14)."""
    raise NotImplementedError("pace.safety.guards.check_load")
