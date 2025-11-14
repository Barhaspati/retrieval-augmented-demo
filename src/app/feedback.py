"""Utilities for recording user feedback about answers."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4

from . import config


def _feedback_file() -> Path:
    config.FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    return config.FEEDBACK_DIR / "events.jsonl"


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

    return {
        "status": "stored",
        "record": record,
        "file": str(file_path.relative_to(config.BASE_DIR)),
    }
