"""Command line interface for the RAG demo."""
from __future__ import annotations

import json
from typing import Optional

import click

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
    chunk_count = ingest_documents(target, status_callback=click.echo)
    click.echo(click.style(f"Finished ingesting {chunk_count} chunks from {target}.", bold=True))


@cli.command()
@click.argument("question", type=str)
def query(question: str) -> None:
    """Query the knowledge base with QUESTION."""
    result = retrieve_and_answer(question)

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


def main() -> None:
    cli()


if __name__ == "__main__":  # pragma: no cover
    main()
