"""PACE: Payload-Aware, Cost-Efficient Walking over real terrain.

Pipeline (one subpackage per stage; deck section in brackets, see docs/DECK_MAP.md):

    terrain, sim [BUILD] -> gait, train [ADAPT] -> data, models [LEARN]
      -> planner [OPTIMIZE] -> cost [COST] -> safety [SAFETY] -> eval [TEST]
"""

__version__ = "0.1.0"
