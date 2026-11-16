"""Gait search. Objective: cost of transport + fall penalty, subject to a minimum speed.

TODO (Jay): ``grid_search``, ``random_search``, ``cmaes_search`` with the same signature,
each returning (best_params, best_score, n_walks) so they compare fairly.

Concept: CMA-ES is a black-box optimiser: sample a population of gait settings, keep the
best, shift the search, repeat. It gives a fair tuned baseline between the stock trot and
SAC. A first pass (one setting per slope band) lives in ``pace.play.GAIT_BANDS``. Deck
slide 28; docs/project/CONCEPTS.md#adapt.
"""
