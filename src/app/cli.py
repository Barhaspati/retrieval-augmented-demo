"""Command line interface for the RAG demo."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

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

    def handle_status(message: str) -> None:
        click.echo(message)

    try:
        chunk_count = ingest_documents(
            target,
            status_callback=handle_status,
        )
    except Exception as exc:  # pragma: no cover - CLI robustness
        click.echo(click.style(f"Error while ingesting: {exc}", fg="red"), err=True)
        raise SystemExit(1) from exc

    click.echo(click.style(f"Finished ingesting {chunk_count} nodes from {target}.", bold=True))


@cli.command()
@click.argument("question", type=str)
def query(question: str) -> None:
    """Query the knowledge base with QUESTION."""
    click.echo(click.style("Querying the knowledge base...", fg="cyan"))

    def handle_event(event: Dict[str, Any]) -> None:
        message = str(event.get("message") or event.get("type") or "Update")
        stage = str(event.get("stage") or "").upper()
        prefix = f"[{stage}] " if stage else ""
        click.echo(click.style(f"{prefix}{message}", fg="cyan"))

    try:
        result = retrieve_and_answer(question, callback=handle_event)
    except Exception as exc:  # pragma: no cover - CLI robustness
        click.echo(click.style(f"Error while querying: {exc}", fg="red"), err=True)
        raise SystemExit(1) from exc

    click.echo(click.style("Question:", bold=True))
    click.echo(result["question"])

    standalone = result.get("standalone_question")
    if standalone and standalone.strip() and standalone.strip().lower() != question.strip().lower():
        click.echo()
        click.echo(click.style("Interpreted question:", bold=True))
        click.echo(standalone)

    rewrite = result.get("rewrite") or {}
    justification = rewrite.get("justification") if isinstance(rewrite, dict) else None
    if justification:
        click.echo()
        click.echo(click.style("Rewrite rationale:", bold=True))
        click.echo(justification)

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

    auto_info = result.get("auto_enrichment")
    if auto_info:
        click.echo()
        click.echo(click.style("Auto-enrichment:", bold=True))
        click.echo(json.dumps(auto_info, indent=2))

    feedback_hint = result.get("feedback_hint")
    if feedback_hint:
        click.echo()
        click.echo(click.style("Feedback strategy:", bold=True))
        click.echo(json.dumps(feedback_hint, indent=2))

    follow_up = result.get("follow_up")
    if follow_up:
        click.echo()
        click.echo(click.style("Follow-up guidance:", bold=True))
        click.echo(json.dumps(follow_up, indent=2))

    click.echo()
    click.echo(click.style("Context stats:", bold=True))
    click.echo(json.dumps(result["context_stats"], indent=2))

    strategy = result.get("retrieval_strategy")
    if strategy:
        click.echo()
        click.echo(click.style("Retrieval strategy:", bold=True))
        click.echo(strategy)

    context_preview = result.get("context_preview")
    if context_preview:
        click.echo()
        click.echo(click.style("Context excerpts:", bold=True))
        click.echo(context_preview)

    context_text = result.get("context_text")
    if context_text:
        click.echo()
        click.echo(click.style("Context digest:", bold=True))
        click.echo(context_text)


def main() -> None:
    cli()


if __name__ == "__main__":  # pragma: no cover
    main()
