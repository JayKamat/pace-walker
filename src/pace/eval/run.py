"""End-to-end evaluation on a site (deck slides 61-66).

TODO (both): run the configs over seeds on a site and report metrics with 95% intervals.
The held-out site is read only here, only at the end.
"""

from __future__ import annotations


def run(site, seeds, configs):
    """Return a report table: one row per config, metrics with 95% intervals (deck slide 11).

    First test (slide 11): the same seeds reproduce the same table.
    """
    raise NotImplementedError("pace.eval.run.run: Jay + Henry")
