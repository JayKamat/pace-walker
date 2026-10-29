"""Semantic layer: one definition of each metric, used by every query and report.

TODO (Henry): write each metric as a DuckDB SQL expression over the walk-log table,
e.g. falls per 100 m, relative energy per meter, mean speed.
"""

METRICS: dict[str, str] = {}
