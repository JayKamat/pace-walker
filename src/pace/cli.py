"""Command-line entry point: `uv run pace --help`."""

from __future__ import annotations

import typer

from pace import __version__

app = typer.Typer(help="PACE pipeline commands.", no_args_is_help=True)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def doctor(walk: bool = typer.Option(True, help="Also step the Leaper for 20 control steps.")):
    """Check this machine's setup (Python, packages, ARC-RL, MuJoCo)."""
    from pace import doctor as d

    n = d.run(walk=walk)
    typer.echo("All good." if n == 0 else f"{n} problem(s) found.")
    raise typer.Exit(code=1 if n else 0)


# Pipeline stages get their own commands as they are built, e.g.
#   pace terrain fetch --site quincy     (Henry)
#   pace sim walk --payload 0.2          (Jay)
#   pace eval run --site <held-out>      (both)

if __name__ == "__main__":
    app()
