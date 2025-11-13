"""Command line interface for the RAG demo."""
from __future__ import annotations

import json
from typing import Any, Optional

import click
from tqdm.auto import tqdm

from . import config
from .ingest import ingest_documents
from .retrieval import retrieve_and_answer


@click.group()
def cli() -> None:
    """Retrieve-augmented generation demo commands."""


@cli.command()
@click.argument("path", required=False, type=click.Path(exists=False))
def ingest(path: Optional[str]) -> None:
    """Ingest documents from PATH (defaults to ./documents)."""
    target = path or str(config.DOCUMENTS_DIR)
    progress_bar: Optional[Any] = None

    def handle_status(message: str) -> None:
        if progress_bar is not None:
            progress_bar.write(message)
        else:
            click.echo(message)

    def handle_progress(completed: int, total: int) -> None:
        nonlocal progress_bar
        if progress_bar is None:
            progress_bar = tqdm(total=total, unit="chunk", leave=True)
        progress_bar.total = total
        progress_bar.update(max(0, completed - progress_bar.n))
        if completed >= total:
            progress_bar.close()
            progress_bar = None

    try:
        chunk_count = ingest_documents(
            target,
            status_callback=handle_status,
            progress_callback=handle_progress,
        )
    finally:
        if progress_bar is not None:
            progress_bar.close()

    click.echo(click.style(f"Finished ingesting {chunk_count} chunks from {target}.", bold=True))


@cli.command()
@click.argument("question", type=str)
def query(question: str) -> None:
    """Query the knowledge base with QUESTION."""
    click.echo(click.style("Querying the knowledge base...", fg="cyan"))
    try:
        result = retrieve_and_answer(question)
    except Exception as exc:  # pragma: no cover - CLI robustness
        click.echo(click.style(f"Error while querying: {exc}", fg="red"), err=True)
        raise SystemExit(1) from exc

    click.echo(click.style("Question:", bold=True))
    click.echo(result["question"])

    click.echo()
    click.echo(click.style("Retrieved sources:", bold=True))
    for idx, source in enumerate(result["sources"], start=1):
        click.echo(f"  {idx}. {source}")
    if not result["sources"]:
        click.echo("  (no sources retrieved)")

    click.echo()
    click.echo(click.style("Structured answer:", bold=True))
    click.echo(json.dumps(result["answer"], indent=2))

    click.echo()
    click.echo(click.style("Completeness assessment:", bold=True))
    click.echo(json.dumps(result["completeness"], indent=2))

    click.echo()
    click.echo(click.style("Context stats:", bold=True))
    click.echo(json.dumps(result["context_stats"], indent=2))

    strategy = result.get("retrieval_strategy")
    if strategy:
        click.echo()
        click.echo(click.style("Retrieval strategy:", bold=True))
        click.echo(strategy)


def main() -> None:
    cli()


if __name__ == "__main__":  # pragma: no cover
    main()
