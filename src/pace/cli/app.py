"""The shared Typer app and global options."""

from __future__ import annotations

import logging

import typer

app = typer.Typer(help="PACE pipeline commands (simulation only).", no_args_is_help=True)


def split_list(text: str, cast=str) -> list:
    """``"a, b"`` -> ``["a", "b"]`` (with ``cast`` applied)."""
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


@app.callback()
def main(
    verbose: int = typer.Option(
        0, "--verbose", "-v", count=True, help="More log output (-v info, -vv debug)."
    ),
) -> None:
    level = logging.WARNING - 10 * min(verbose, 2)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
