"""Auto-enrichment helpers used when the completeness judge flags gaps."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional
from urllib.parse import quote, unquote, urlparse

import requests

from . import config


_REQUEST_HEADERS = {"User-Agent": config.AUTO_ENRICH_USER_AGENT}

_GENERIC_SUGGESTIONS = {
    "authoritative references covering the topic in more depth",
    "search engine results",
    "could you clarify",
}


def _tokenise(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {token for token in tokens if len(token) > 2}


def _has_overlap(*texts: str) -> bool:
    cleaned_sets = [_tokenise(text) for text in texts if text]
    cleaned_sets = [tokens for tokens in cleaned_sets if tokens]
    if len(cleaned_sets) < 2:
        return False
    intersection = cleaned_sets[0]
    for token_set in cleaned_sets[1:]:
        intersection = intersection & token_set
        if not intersection:
            return False
    return bool(intersection)


@dataclass
class AutoEnrichmentResult:
    """Outcome of an auto-enrichment attempt."""

    status: str
    query: Optional[str] = None
    source: Optional[str] = None
    source_url: Optional[str] = None
    title: Optional[str] = None
    summary: Optional[str] = None
    reason: Optional[str] = None
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, object]:
        payload = {
            "status": self.status,
            "query": self.query,
            "source": self.source,
            "source_url": self.source_url,
            "title": self.title,
            "summary": self.summary,
        }
        if self.reason:
            payload["reason"] = self.reason
        if self.error:
            payload["error"] = self.error
        return payload

def _candidate_queries(question: str, suggestions: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    candidates: List[str] = []

    def _add(value: str) -> None:
        cleaned = re.sub(r"\s+", " ", value).strip()
        if not cleaned:
            return
        lowered = cleaned.lower()
        if lowered in seen:
            return
        if len(cleaned) > 120:
            return
        if not re.search(r"[a-z]", cleaned, re.IGNORECASE):
            return
        if lowered in _GENERIC_SUGGESTIONS:
            return
        if lowered.startswith("llm error"):
            return
        seen.add(lowered)
        candidates.append(cleaned)

    for suggestion in suggestions:
        if not isinstance(suggestion, str):
            continue
        _add(suggestion)

    _add(question)
    return candidates


def _search_wikipedia_titles(query: str, timeout: float, limit: int = 5) -> List[str]:
    """Return possible article titles for a Wikipedia search query."""

    params = {
        "action": "query",
        "list": "search",
        "format": "json",
        "srlimit": str(limit),
        "srsearch": query,
    }
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params=params,
        timeout=timeout,
        headers=_REQUEST_HEADERS,
    )
    response.raise_for_status()
    data = response.json()
    search_results = data.get("query", {}).get("search", [])
    titles: List[str] = []
    for entry in search_results:
        title = entry.get("title") if isinstance(entry, dict) else None
        if title:
            titles.append(title)
    return titles


def _fetch_wikipedia_summary(query: str, timeout: float) -> Optional[Dict[str, str]]:
    base_url = "https://en.wikipedia.org/api/rest_v1/page/summary/"
    attempted: set[str] = set()

    def _try_fetch(title: str) -> Optional[Dict[str, str]]:
        key = title.lower()
        if key in attempted:
            return None
        attempted.add(key)

        url = f"{base_url}{quote(title)}"
        response = requests.get(url, timeout=timeout, headers=_REQUEST_HEADERS)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        data = response.json()
        extract = (data.get("extract") or "").strip()
        if not extract:
            return None
        content_urls = data.get("content_urls") or {}
        desktop = content_urls.get("desktop") or {}
        mobile = content_urls.get("mobile") or {}
        page_url = desktop.get("page") or mobile.get("page")
        found_title = data.get("title") or title
        return {
            "title": found_title,
            "text": extract,
            "url": page_url or url,
            "source": "wikipedia",
        }

    for candidate in (query, query.title()):
        result = _try_fetch(candidate)
        if result:
            return result

    for search_title in _search_wikipedia_titles(query, timeout):
        result = _try_fetch(search_title)
        if result:
            return result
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


def _extract_wikipedia_title(url: str) -> Optional[str]:
    """Return the article title from a Wikipedia URL, if available."""

    if not url:
        return None
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    if not parsed.netloc or "wikipedia.org" not in parsed.netloc:
        return None
    parts = [segment for segment in parsed.path.split("/") if segment]
    if not parts:
        return None
    if parts[0].lower() == "wiki" and len(parts) > 1:
        title_segment = parts[1]
    else:
        title_segment = parts[-1]
    if not title_segment:
        return None
    title = unquote(title_segment.replace("_", " "))
    return title.strip() or None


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
            payload = _fetch_duckduckgo_summary(candidate, request_timeout)
            if payload is None:
                payload = _fetch_wikipedia_summary(candidate, request_timeout)
            if payload is not None and payload.get("source") == "duckduckgo":
                wiki_title = _extract_wikipedia_title(payload.get("url", ""))
                if wiki_title:
                    wiki_payload = _fetch_wikipedia_summary(wiki_title, request_timeout)
                    if wiki_payload is not None:
                        payload = wiki_payload
        except requests.RequestException as exc:  # pragma: no cover - network variability
            last_error = str(exc)
            notify(f"Auto-enrichment fetch failed: {exc}")
            continue

        if payload is None:
            notify("No enrichment summary found.")
            continue

        summary_text = (payload.get("text") or "").strip()
        if not summary_text:
            notify("No enrichment summary found.")
            continue

        title = (payload.get("title") or "").strip().lower()
        if title == "wikipedia" or summary_text.lower().startswith("wikipedia is a free online encyclopedia"):
            notify("Auto-enrichment summary was generic; skipping.")
            continue

        if not _has_overlap(question, candidate, summary_text):
            notify("Auto-enrichment summary appeared unrelated; skipping.")
            continue

        notify(
            "Fetched auto-enrichment summary from "
            f"{payload.get('source', 'external')}"
        )

        return AutoEnrichmentResult(
            status="fetched",
            query=candidate,
            source=payload.get("source"),
            source_url=payload.get("url"),
            title=payload.get("title"),
            summary=summary_text,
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
