"""Auto-enrichment helpers used when the completeness judge flags gaps."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional
from urllib.parse import quote

import requests

from . import config
from .ingest import ingest_documents


_REQUEST_HEADERS = {"User-Agent": config.AUTO_ENRICH_USER_AGENT}


@dataclass
class AutoEnrichmentResult:
    """Outcome of an auto-enrichment attempt."""

    status: str
    query: Optional[str] = None
    source_url: Optional[str] = None
    document_path: Optional[str] = None
    ingested_nodes: int = 0
    reason: Optional[str] = None
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, object]:
        payload = {
            "status": self.status,
            "query": self.query,
            "source_url": self.source_url,
            "document_path": self.document_path,
            "ingested_nodes": self.ingested_nodes,
        }
        if self.reason:
            payload["reason"] = self.reason
        if self.error:
            payload["error"] = self.error
        return payload


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "auto-enrichment"


def _candidate_queries(question: str, suggestions: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    candidates: List[str] = []

    def _add(value: str) -> None:
        cleaned = re.sub(r"\s+", " ", value).strip()
        if not cleaned:
            return
        if cleaned.lower() in seen:
            return
        seen.add(cleaned.lower())
        candidates.append(cleaned)

    for suggestion in suggestions:
        if not isinstance(suggestion, str):
            continue
        _add(suggestion)

    _add(question)
    return candidates


def _fetch_wikipedia_summary(query: str, timeout: float) -> Optional[Dict[str, str]]:
    base_url = "https://en.wikipedia.org/api/rest_v1/page/summary/"
    for candidate in (query, query.title()):
        url = f"{base_url}{quote(candidate)}"
        response = requests.get(url, timeout=timeout, headers=_REQUEST_HEADERS)
        if response.status_code == 404:
            continue
        response.raise_for_status()
        data = response.json()
        extract = (data.get("extract") or "").strip()
        if not extract:
            continue
        content_urls = data.get("content_urls") or {}
        desktop = content_urls.get("desktop") or {}
        mobile = content_urls.get("mobile") or {}
        page_url = desktop.get("page") or mobile.get("page")
        title = data.get("title") or candidate
        return {
            "title": title,
            "text": extract,
            "url": page_url or url,
            "source": "wikipedia",
        }
    return None


def _fetch_duckduckgo_summary(query: str, timeout: float) -> Optional[Dict[str, str]]:
    params = {
        "q": query,
        "format": "json",
        "no_html": "1",
        "skip_disambig": "1",
    }
    response = requests.get(
        "https://api.duckduckgo.com/",
        params=params,
        timeout=timeout,
        headers=_REQUEST_HEADERS,
    )
    response.raise_for_status()
    data = response.json()
    abstract = (data.get("AbstractText") or "").strip()
    if abstract:
        return {
            "title": data.get("Heading") or query,
            "text": abstract,
            "url": data.get("AbstractURL") or data.get("Image") or "https://duckduckgo.com/",
            "source": "duckduckgo",
        }

    related = data.get("RelatedTopics") or []
    for entry in related:
        if isinstance(entry, dict):
            text = (entry.get("Text") or "").strip()
            if text:
                return {
                    "title": entry.get("FirstURL") or query,
                    "text": text,
                    "url": entry.get("FirstURL") or "https://duckduckgo.com/",
                    "source": "duckduckgo",
                }
    return None


def _write_enrichment_document(query: str, payload: Dict[str, str]) -> Path:
    timestamp = datetime.now(timezone.utc).isoformat()
    slug = _slugify(query)
    digest = hashlib.sha1(query.encode("utf-8")).hexdigest()[:8]
    file_name = f"{slug}-{digest}.md"
    target_dir = config.AUTO_ENRICH_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / file_name
    if file_path.exists():
        return file_path

    sections = [
        f"# Auto-enrichment for \"{payload.get('title') or query}\"",
        "",
        f"- Query: {query}",
        f"- Source: {payload.get('url', 'unknown')}",
        f"- Retrieved: {timestamp}",
        "",
        payload.get("text", "No summary available."),
    ]
    file_path.write_text("\n".join(sections), encoding="utf-8")
    return file_path


def auto_enrich(
    question: str,
    suggestions: Iterable[str],
    *,
    emit: Optional[Callable[[str], None]] = None,
    request_timeout: float = 10.0,
) -> AutoEnrichmentResult:
    """Attempt to fetch external knowledge when the completeness judge flags gaps."""

    def notify(message: str) -> None:
        if emit is not None:
            emit(message)

    candidates = _candidate_queries(question, suggestions)
    if not candidates:
        return AutoEnrichmentResult(status="skipped", reason="no-candidates")

    last_error: Optional[str] = None
    for candidate in candidates:
        notify(f"Searching external sources for '{candidate}'…")
        try:
            payload = _fetch_wikipedia_summary(candidate, request_timeout)
            if payload is None:
                payload = _fetch_duckduckgo_summary(candidate, request_timeout)
        except requests.RequestException as exc:  # pragma: no cover - network variability
            last_error = str(exc)
            notify(f"Auto-enrichment fetch failed: {exc}")
            continue

        if payload is None:
            notify("No enrichment summary found.")
            continue

        document_path = _write_enrichment_document(candidate, payload)
        if not document_path.exists():
            continue

        notify(f"Wrote auto-enrichment note to {document_path}.")

        def ingestion_status(message: str) -> None:
            notify(message)

        try:
            relative_path = str(document_path.relative_to(config.BASE_DIR))
        except ValueError:  # pragma: no cover - fallback path resolution
            relative_path = str(document_path)

        try:
            ingested_nodes = ingest_documents(
                None,
                status_callback=ingestion_status,
            )
        except Exception as exc:  # pragma: no cover - ingestion failure
            return AutoEnrichmentResult(
                status="failed",
                query=candidate,
                source_url=payload.get("url"),
                document_path=relative_path,
                reason="ingestion-error",
                error=str(exc),
            )

        notify(
            f"Rebuilt index with {ingested_nodes} nodes including enrichment document."
        )

        return AutoEnrichmentResult(
            status="ingested",
            query=candidate,
            source_url=payload.get("url"),
            document_path=relative_path,
            ingested_nodes=ingested_nodes,
        )

    return AutoEnrichmentResult(
        status="failed",
        reason="no-content",
        error=last_error,
    )


def maybe_auto_enrich(
    question: str,
    completeness: Dict[str, object],
    *,
    emit: Optional[Callable[[str], None]] = None,
) -> Optional[Dict[str, object]]:
    """Trigger enrichment when completeness is low or gaps are present."""

    completeness_level = str(completeness.get("completeness", "")).lower()
    gaps = completeness.get("gaps") or []
    suggestions = completeness.get("enrichment_sources") or []

    should_attempt = False
    if completeness_level in {"low"}:
        should_attempt = True
    elif isinstance(gaps, list) and gaps:
        should_attempt = True
    elif suggestions:
        should_attempt = True

    if not should_attempt:
        return None

    if emit is not None:
        emit("Low completeness detected – attempting auto-enrichment…")

    result = auto_enrich(question, suggestions, emit=emit)
    return result.as_dict()
