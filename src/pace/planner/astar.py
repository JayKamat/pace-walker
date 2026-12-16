"""Search planners (deck slides 41-49). The Oct 7 prototype is prototypes/arcpath/planners.py.

TODO (Henry): A* over (tile, one of 8 headings) with an admissible heuristic; baselines
Dijkstra (weight 0), weighted A*, shortest path, slope cut-off. Return a common result
type with path, cost, node expansions and runtime.

Concept: a cost map gives each tile length + lam * (-ln(1 - p_fall)); A* finds the cheapest
route with a heuristic that never overestimates, so it stays optimal. Shortest route vs
least-cost route is PACE's core comparison (job A: least-cost is 9 % longer, falls 11.0 ->
1.0 with the terrain gait, PRELIMINARY). Stand-in today: ``pace.play.grid_routes``. Deck
slides 42-47; docs/project/CONCEPTS.md#optimize.
"""

from __future__ import annotations


def astar(grid, cost, start, goal, h):
    """Return (route, expansions, runtime_s) over tile x 8 headings (deck slide 11).

    First test (slide 11): same cost as Dijkstra on small grids.
    """
    raise NotImplementedError("pace.planner.astar.astar: Henry")
