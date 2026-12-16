"""report: figures from the walk table."""

from __future__ import annotations

import typer

from pace.cli.app import app

report_app = typer.Typer(help="Figures for the report and the deck (simulation only).")
app.add_typer(report_app, name="report", no_args_is_help=True)


@report_app.callback()
def _group() -> None:
    """Keeps `report` a command group while it has a single command."""


@report_app.command("load")
def load(
    walks: str = typer.Option("", help="Walk table folder (default data/processed/walks)."),
    out: str = typer.Option("", help="PNG path (default reports/figures/slide22_load_effect.png)."),
):
    """What a load does to speed, energy and falls (deck slide 22)."""
    from pace import report

    try:
        path = report.load_effect_figure(walks or None, out or None)
        tables = report.load_effect_tables(report.read_walks(walks or None))
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(tables["flat"].round(3).to_string(index=False))
    typer.echo(tables["uphill"].round(3).to_string(index=False))
    typer.echo(f"figure: {path}")


def _run(make):
    try:
        path = make()
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"figure: {path}")


@report_app.command("dataset")
def dataset(
    walks: str = typer.Option("", help="Walk table folder (default data/processed/walks)."),
    out: str = typer.Option("", help="PNG path (default reports/figures/slot23_dataset.png)."),
):
    """What the walk table holds after the first logging runs (deck slot 23)."""
    from pace import report

    _run(lambda: report.dataset_figure(walks or None, out or None))


@report_app.command("routes")
def routes(
    run: str = typer.Option("", help="A job_routes run folder (default: the newest in runs/)."),
    out: str = typer.Option("", help="PNG path (default reports/figures/job<job>_routes.png)."),
):
    """Routes and gaits compared on a site job, from a `job_routes` run."""
    from pace import report

    _run(lambda: report.routes_figure(run or None, out or None))


@report_app.command("pipeline")
def pipeline(
    out: str = typer.Option("", help="PNG path (default reports/figures/pipeline.png)."),
):
    """The pipeline diagram: every stage and what is built today."""
    from pace import report

    _run(lambda: report.pipeline_figure(out or None))
