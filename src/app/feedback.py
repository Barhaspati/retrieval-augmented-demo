"""Feedback persistence and strategy helpers."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from difflib import get_close_matches
from functools import lru_cache
from math import ceil
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from uuid import uuid4

from . import config


def _feedback_file() -> Path:
    config.FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    return config.FEEDBACK_DIR / "events.jsonl"


def _normalise_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower())


@lru_cache(maxsize=1)
def _feedback_summary_cache() -> Dict[str, Dict[str, Any]]:
    """Load stored feedback and aggregate basic statistics."""

    file_path = _feedback_file()
    if not file_path.exists():
        return {}

    summary: Dict[str, Dict[str, Any]] = {}
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            question = str(record.get("question") or "").strip()
            rating = str(record.get("rating") or "").strip().lower()
            if not question or rating not in {"up", "down"}:
                continue

            key = _normalise_question(question)
            entry = summary.setdefault(
                key,
                {
                    "positive": 0,
                    "negative": 0,
                    "examples": [],
                    "last_rating": None,
                    "last_timestamp": None,
                },
            )
            entry["examples"].append(question)
            if rating == "up":
                entry["positive"] += 1
            else:
                entry["negative"] += 1
            entry["last_rating"] = rating
            timestamp = record.get("timestamp")
            if isinstance(timestamp, str) and timestamp:
                entry["last_timestamp"] = timestamp

    for entry in summary.values():
        entry["examples"] = sorted(dict.fromkeys(entry["examples"]))

    return summary


def load_feedback_summary() -> Dict[str, Dict[str, Any]]:
    """Return a copy of the aggregated feedback statistics."""

    cache = _feedback_summary_cache()
    return {key: dict(value) for key, value in cache.items()}


def feedback_hint_for_question(question: str) -> Optional[Dict[str, Any]]:
    """Suggest retrieval adjustments based on historical feedback."""

    summary = _feedback_summary_cache()
    if not summary:
        return None

    key = _normalise_question(question)
    entry = summary.get(key)
    matched_key: Optional[str] = None
    if entry is None:
        matches = get_close_matches(key, summary.keys(), n=1, cutoff=0.7)
        if matches:
            matched_key = matches[0]
            entry = summary.get(matches[0])
    if not entry:
        return None

    positives = int(entry.get("positive", 0))
    negatives = int(entry.get("negative", 0))
    total = positives + negatives
    if total == 0:
        return None

    strength = config.FEEDBACK_INFLUENCE
    strength = max(0.0, min(1.0, strength))

    strategy = "balanced"
    adjustments: Dict[str, Any] = {}
    reason = "Collected feedback is mixed so no automatic adjustments were applied."

    base_top_k = 4
    matched_example: Optional[str] = None
    examples = entry.get("examples", []) or []
    if examples:
        matched_example = examples[0]

    if negatives > positives:
        strategy = "boost_retrieval"
        if strength > 0:
            delta = max(1, ceil(4 * strength))
            adjustments["vector_top_k"] = base_top_k + delta
            adjustments["research_mode_bias"] = strength
        reason = (
            "Past answers for similar questions received more negative than positive feedback, "
            "so the pipeline will expand retrieval depth and (probabilistically) enable research mode "
            "based on the configured feedback influence."
        )
    elif positives > 0 and negatives == 0:
        strategy = "reinforce_success"
        if strength > 0:
            delta = max(0, ceil(2 * strength))
            if delta:
                adjustments["vector_top_k"] = base_top_k + delta
        reason = (
            "Previous answers for similar questions received positive feedback. Maintaining the "
            "current retrieval strategy."
        )

    stats = {
        "positive": positives,
        "negative": negatives,
        "total": total,
        "examples": list(entry.get("examples", [])),
        "last_rating": entry.get("last_rating"),
        "last_timestamp": entry.get("last_timestamp"),
    }
    if matched_key:
        stats["matched_key"] = matched_key
    if matched_example:
        stats.setdefault("matched_example", matched_example)

    hint = {
        "strategy": strategy,
        "reason": reason,
        "influence": strength,
        "stats": stats,
    }
    if adjustments:
        hint["adjustments"] = adjustments
    return hint


def iter_feedback_records() -> Iterable[Dict[str, Any]]:
    """Yield stored feedback records without caching."""

    cache = _feedback_summary_cache()
    for key, entry in cache.items():
        yield {
            "question_key": key,
            "positive": entry.get("positive", 0),
            "negative": entry.get("negative", 0),
            "examples": list(entry.get("examples", [])),
            "last_rating": entry.get("last_rating"),
            "last_timestamp": entry.get("last_timestamp"),
        }


def record_feedback(
    *,
    question: str,
    answer: str,
    rating: str,
    notes: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist a feedback entry and return the stored record."""

    timestamp = datetime.now(timezone.utc).isoformat()
    record = {
        "id": uuid4().hex,
        "timestamp": timestamp,
        "question": question,
        "answer": answer,
        "rating": rating,
    }
    if notes:
        record["notes"] = notes.strip()
    if metadata:
        record["metadata"] = metadata

    file_path = _feedback_file()
    with file_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    _feedback_summary_cache.cache_clear()

    return {
        "status": "stored",
        "record": record,
        "file": str(file_path.relative_to(config.BASE_DIR)),
    }
