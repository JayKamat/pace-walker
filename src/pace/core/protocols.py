"""Interfaces each stage implements, so implementations can be swapped by name
(see ``pace.registry``). Structural typing: any class with these methods fits.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pace.core.types import CostBreakdown, Route, TileGrid


@runtime_checkable
class Walker(Protocol):
    """Produces motor commands for one robot env (deck slides 24-28): CPG trot, SAC policy."""

    name: str

    def reset(self) -> None: ...

    def act(self) -> Any:
        """Action for the current state (12 values in [-1, 1] for the Leaper)."""

    def advance(self) -> None:
        """Called once after every env step (e.g. move the CPG clock on)."""

    def settings(self) -> dict: ...


@runtime_checkable
class Planner(Protocol):
    """Finds a route over a tile grid (deck slides 41-49)."""

    def plan(self, grid: TileGrid, cost: Any, start: tuple, goal: tuple) -> Route: ...


@runtime_checkable
class RiskModel(Protocol):
    """Predicts fall chance, energy and speed (deck slides 32-40)."""

    def fit(self, walks: Any, groups: Any) -> RiskModel: ...

    def predict(self, x: Any) -> Any: ...


@runtime_checkable
class CostModel(Protocol):
    """Prices a job in dollars (deck slides 50-57)."""

    def cost_per_job(self, route: Route, platform: dict, prices: dict) -> CostBreakdown: ...
