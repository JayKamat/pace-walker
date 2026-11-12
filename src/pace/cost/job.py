"""Cost per job (deck slides 52-55).

    cost_per_job = trips x (hours x (robot + operator) + kWh x price_kWh) + P(fall) x C_fall
    trips = ceil(load / load per trip)

TODO (Henry): implement with prices from configs/prices.yaml.
"""

from __future__ import annotations


def cost_per_job(route, platform, prices) -> dict:
    """Return {"energy", "time", "fall", "total"} in dollars (deck slide 11).

    First test (slide 11): trips = ceil(load / load per trip).
    """
    raise NotImplementedError("pace.cost.job.cost_per_job: Henry")
