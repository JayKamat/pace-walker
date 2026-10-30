"""Search planners (deck slides 41-49). The Oct 7 prototype is prototypes/arcpath/planners.py.

TODO (Henry): A* over (tile, one of 8 headings) with an admissible heuristic; baselines
Dijkstra (weight 0), weighted A*, shortest path, slope cut-off. Return a common result
type with path, cost, node expansions and runtime.
"""

from __future__ import annotations


def astar(grid, cost, start, goal, h):
    """Return (route, expansions, runtime_s) over tile x 8 headings (deck slide 11).

    First test (slide 11): same cost as Dijkstra on small grids.
    """
    raise NotImplementedError("pace.planner.astar.astar: Henry")
