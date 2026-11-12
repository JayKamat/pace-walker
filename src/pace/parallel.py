"""Run independent jobs in parallel processes, keeping results in job order.

Each job builds its own MuJoCo env, so results are identical to running them one by one
with the same seeds; only wall time changes. ``workers=1`` runs in this process.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor

log = logging.getLogger(__name__)


def map_jobs(fn: Callable, jobs: Iterable, workers: int = 1) -> list:
    """``[fn(job) for job in jobs]``, spread over ``workers`` processes. ``fn`` must be a
    module-level function and each job picklable."""
    jobs = list(jobs)
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if workers == 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    workers = min(workers, len(jobs))
    log.info("running %d jobs on %d processes", len(jobs), workers)
    # spawn: safe with MuJoCo / OpenGL on every OS (fork is not on macOS)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(fn, jobs))
