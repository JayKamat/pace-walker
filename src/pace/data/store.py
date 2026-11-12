"""Walk table storage: Parquet files with DuckDB views (deck slides 11, 13).

TODO (Henry): ``append`` validates rows against ``WalkRecord`` and writes Parquet;
``query`` runs SQL over DuckDB views that use the definitions in configs/metrics.yaml.
"""

from __future__ import annotations


def append(records) -> int:
    """Validate and store walk records; return how many were written.

    First test (slide 11): bad rows are rejected by the schema.
    """
    raise NotImplementedError("pace.data.store.append: Henry")


def query(sql: str):
    """Run SQL over the walk and tile views; returns a pandas DataFrame."""
    raise NotImplementedError("pace.data.store.query: Henry")
