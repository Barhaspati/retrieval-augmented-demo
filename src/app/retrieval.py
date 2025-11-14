"""Retrieval and answer synthesis pipeline using LlamaIndex."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import statistics
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple, TypedDict

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import NodeWithScore

from .llm import (
    ANSWER_SYSTEM_PROMPT,
    COMPLETENESS_SYSTEM_PROMPT,
    FOLLOWUP_SYSTEM_PROMPT,
    QUESTION_REWRITE_SYSTEM_PROMPT,
    RESEARCH_PLANNER_SYSTEM_PROMPT,
)
from .llm import ask_json, configure_llamaindex
from .enrichment import maybe_auto_enrich
from .feedback import feedback_hint_for_question
from .graphstore import load_knowledge_graph
from .vectorstore import load_index

MAX_CONTEXT_ENTRIES = 6
MAX_HISTORY_MESSAGES = 8

REASONING_KEYWORDS = (
    "derive",
    "derivation",
    "deduce",
    "calculate",
    "calculation",
    "compute",
    "determine",
    "estimate",
    "approximate",
    "prove",
    "show",
    "work out",
    "figure out",
    "solve",
)


RESEARCH_KEYWORDS = (
    "research",
    "investigate",
    "investigation",
    "researcher",
    "deep dive",
    "deep-dive",
    "use your mind",
    "use your brain",
    "think properly",
    "think back",
    "think deeply",
    "heavy lifting",
    "agent",
    "reason through",
    "study",
)


ANSWER_TEXT_KEYS = (
    "answer",
    "response",
    "content",
    "text",
    "message",
    "value",
    "output",
    "result",
    "completion",
)

ANSWER_TEXT_EXCLUDE_KEYS = {
    "question",
    "standalone_question",
    "history",
    "history_text",
    "conversation",
    "context",
    "context_preview",
    "context_text",
    "context_stats",
    "follow_up",
    "rewrite",
    "sources",
}


RESEARCH_PLAN_KEYS = (
    ("objectives", "Objectives"),
    ("memory_highlights", "Memory highlights"),
    ("evidence", "Evidence"),
    ("insights", "Insights"),
    ("gaps", "Gaps"),
    ("next_steps", "Next steps"),
)


def _latest_system_metadata(history: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    """Return the most recent JSON metadata payload emitted via system messages."""

    for item in reversed(history):
        if item.get("role") != "system":
            continue
        content = item.get("content", "").strip()
        if not content:
            continue
        try:
            data = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            return data
    return {}


class ContextEntry(TypedDict, total=False):
    """Structured representation of a retrieved node excerpt."""

    rank: int
    score: float
    source: str
    excerpt: str


METADATA_SYSTEM_KEYS = {
    "derivation_requested",
    "follow_up_pending",
    "research_mode",
    "research_plan_present",
}


Callback = Callable[[Dict[str, Any]], None]


def _emit(callback: Callback | None, **event: Any) -> None:
    """Safely emit a structured event to the optional callback."""

    if callback is None:
        return
    try:
        callback(dict(event))
    except Exception:  # pragma: no cover - defensive best effort
        return


def _node_text(node_with_score: NodeWithScore) -> str:
    node = node_with_score.node
    content_getter = getattr(node, "get_content", None)
    if callable(content_getter):
        return content_getter() or ""
    return getattr(node, "text", "") or ""


def _is_low_value_text(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return True
    short_phrases = {
        "no relationships found.",
        "no relationships found",
        "i am sorry, i cannot answer your question.",
        "i cannot answer your question.",
        "unknown",
        "no.",
        "no",
        "none",
    }
    if lowered in short_phrases:
        return True
    apology_tokens = (
        "i am sorry",
        "sorry,",
        "cannot answer",
        "no relevant relationships",
        "do not have any information",
        "no information",
        "not enough information",
        "insufficient information",
        "impossible to determine",
        "unable to determine",
        "unable to fulfill",
        "unable to fulfil",
        "no available information",
        "no available data",
    )
    return any(token in lowered for token in apology_tokens)


def _build_context(nodes: Sequence[NodeWithScore]) -> List[ContextEntry]:
    entries: List[ContextEntry] = []
    for idx, node_with_score in enumerate(nodes, start=1):
        metadata = node_with_score.node.metadata or {}
        source = metadata.get("file_path") or metadata.get(
            "source") or "unknown"
        raw_text = _node_text(node_with_score).strip()
        if not raw_text:
            continue
        single_line = re.sub(r"\s+", " ", raw_text)
        excerpt = single_line[:600] + ("…" if len(single_line) > 600 else "")
        if _is_low_value_text(excerpt):
            continue
        score = float(node_with_score.score or 0.0)
        entries.append(
            ContextEntry(
                rank=idx,
                score=score,
                source=str(source),
                excerpt=excerpt,
            )
        )
    return entries


def _format_context_preview(entries: Sequence[ContextEntry]) -> str:
    parts: List[str] = []
    for idx, entry in enumerate(entries, start=1):
        score = float(entry.get("score", 0.0))
        parts.append(
            f"[{idx}] {entry.get('source', 'unknown')} (score={score:.3f})\n"
            f"{entry.get('excerpt', '')}"
        )
    return "\n\n".join(parts)


def _format_context_text(entries: Sequence[ContextEntry]) -> str:
    lines: List[str] = []
    for entry in entries:
        rank = entry.get("rank")
        source = entry.get("source", "unknown")
        score = float(entry.get("score", 0.0))
        header = f"[{rank}] {source} (score={score:.3f})" if rank is not None else f"{source} (score={score:.3f})"
        excerpt = entry.get("excerpt", "")
        lines.append(f"{header}\n{excerpt}")
    return "\n\n".join(lines)


def _format_history_text(history: Sequence[Dict[str, str]]) -> str:
    if not history:
        return ""
    lines: List[str] = []
    for item in history:
        role = item.get("role", "").strip().upper()
        content = item.get("content", "").strip()
        if not role or not content:
            continue
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def _context_statistics(nodes: Sequence[NodeWithScore]) -> Dict[str, Any]:
    if not nodes:
        return {"document_count": 0, "avg_score": 0.0, "total_chars": 0}
    scores = [node_with_score.score or 0.0 for node_with_score in nodes]
    total_chars = sum(len(_node_text(node_with_score))
                      for node_with_score in nodes)
    return {
        "document_count": len(nodes),
        "avg_score": float(statistics.mean(scores)) if scores else 0.0,
        "min_score": float(min(scores)) if scores else 0.0,
        "max_score": float(max(scores)) if scores else 0.0,
        "total_chars": total_chars,
    }


def _retrieve_nodes(question: str, *, top_k: int = 4) -> List[NodeWithScore]:
    configure_llamaindex()
    index = load_index()
    top_k = max(1, int(top_k or 4))
    retriever: VectorIndexRetriever = index.as_retriever(similarity_top_k=top_k)
    return list(retriever.retrieve(question))


def _dedupe_nodes(nodes: Sequence[NodeWithScore]) -> List[NodeWithScore]:
    seen: set[str] = set()
    unique: List[NodeWithScore] = []
    for node_with_score in nodes:
        node = node_with_score.node
        node_id = getattr(node, "node_id", None) or getattr(node, "id_", None)
        if isinstance(node_id, str):
            if node_id in seen:
                continue
            seen.add(node_id)
        unique.append(node_with_score)
    return unique


def _collect_triplets(metadata: Dict[str, Any]) -> List[str]:
    raw_candidates = metadata.get("triplets") or metadata.get("relationships")
    triplets: List[str] = []
    seen: set[str] = set()

    def _record(candidate: Any) -> None:
        text = re.sub(r"\s+", " ", str(candidate)).strip()
        if not text or _is_low_value_text(text) or text in seen:
            return
        seen.add(text)
        triplets.append(text)

    if isinstance(raw_candidates, list):
        for item in raw_candidates:
            if isinstance(item, str):
                _record(item)
            elif isinstance(item, dict):
                parts = [
                    str(item.get(key))
                    for key in ("subject", "relation", "object", "head", "tail")
                    if item.get(key)
                ]
                if parts:
                    _record(" | ".join(parts))
            else:
                _record(item)
    elif isinstance(raw_candidates, dict):
        parts = [
            str(raw_candidates.get(key))
            for key in ("subject", "relation", "object", "head", "tail")
            if raw_candidates.get(key)
        ]
        if parts:
            _record(" | ".join(parts))
    elif isinstance(raw_candidates, str):
        for line in raw_candidates.splitlines():
            _record(line)

    triplet_str = metadata.get("triplet_str")
    if isinstance(triplet_str, str):
        for line in triplet_str.splitlines():
            _record(line)

    return triplets


def _query_knowledge_graph(question: str) -> Tuple[List[NodeWithScore], str | None, List[str]]:
    try:
        configure_llamaindex()
        kg_index = load_knowledge_graph()
    except RuntimeError:
        return [], None, []

    query_engine = kg_index.as_query_engine(
        include_text=True,
        similarity_top_k=6,
        response_mode="tree_summarize",
    )
    response = query_engine.query(question)
    if response is None:
        return [], None, []

    nodes = list(getattr(response, "source_nodes", []) or [])

    summary: str | None = None
    raw_summary = getattr(response, "response", None)
    if raw_summary:
        summary = str(raw_summary).strip() or None
        if summary and _is_low_value_text(summary):
            summary = None

    triplets: List[str] = []
    for node_with_score in nodes:
        metadata = getattr(node_with_score.node, "metadata", {}) or {}
        triplets.extend(_collect_triplets(metadata))

    # Preserve order while deduplicating
    seen: set[str] = set()
    unique_triplets: List[str] = []
    for triplet in triplets:
        if triplet not in seen:
            seen.add(triplet)
            unique_triplets.append(triplet)

    if not nodes and not unique_triplets:
        return [], None, []

    return nodes, summary, unique_triplets


def _normalise_entries(entries: Sequence[ContextEntry]) -> List[ContextEntry]:
    normalised: List[ContextEntry] = []
    for idx, entry in enumerate(entries, start=1):
        normalised.append(
            ContextEntry(
                rank=idx,
                score=float(entry.get("score", 0.0)),
                source=str(entry.get("source", "unknown")),
                excerpt=str(entry.get("excerpt", "")),
            )
        )
    return normalised


def _coerce_answer_text(value: Any, _visited: set[int] | None = None) -> str:
    """Convert loosely structured answer payloads to plain text."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="ignore")

    if _visited is None:
        _visited = set()

    try:
        identity = id(value)
    except Exception:  # pragma: no cover - defensive fallback
        identity = None
    if identity is not None:
        if identity in _visited:
            return ""
        _visited.add(identity)

    if isinstance(value, dict):
        for key in ANSWER_TEXT_KEYS:
            if key in value:
                text = _coerce_answer_text(value.get(key), _visited)
                if text.strip():
                    return text

        pieces: List[str] = []
        for key, item in value.items():
            if key in ANSWER_TEXT_EXCLUDE_KEYS:
                continue
            text = _coerce_answer_text(item, _visited).strip()
            if text:
                pieces.append(text)
        return " ".join(pieces).strip()

    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
        pieces = []
        for item in value:
            text = _coerce_answer_text(item, _visited).strip()
            if text:
                pieces.append(text)
        return " ".join(pieces).strip()

    return str(value)


def _strip_code_fences(text: str) -> str:
    """Remove surrounding Markdown code fences from *text* when present."""

    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _normalise_answer_payload(raw: Any) -> Dict[str, Any]:
    """Ensure the answer payload exposes the expected keys for downstream use."""

    # Handle raw string payloads that may contain JSON fences or fragments.
    if isinstance(raw, str):
        cleaned = _strip_code_fences(raw)
        if cleaned.startswith("{") and cleaned.endswith("}"):
            try:
                parsed = json.loads(cleaned)
            except json.JSONDecodeError:
                pass
            else:
                return _normalise_answer_payload(parsed)
        text = _strip_code_fences(_coerce_answer_text(cleaned))
        return {
            "answer": text or "unknown",
            "confidence": 0.0,
            "missing_info": [],
        }

    if not isinstance(raw, dict):
        text = _strip_code_fences(_coerce_answer_text(raw))
        return {
            "answer": text or "unknown",
            "confidence": 0.0,
            "missing_info": [],
        }

    answer_text = _strip_code_fences(
        _coerce_answer_text(raw.get("answer")) or _coerce_answer_text(raw)
    )
    if not answer_text:
        answer_text = "unknown"

    confidence_raw = raw.get("confidence")
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0.0
    if not math.isfinite(confidence):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    missing_raw = raw.get("missing_info")
    if isinstance(missing_raw, list):
        missing = [
            str(item).strip()
            for item in missing_raw
            if str(item).strip()
        ]
    elif missing_raw is None:
        missing = []
    else:
        missing = [str(missing_raw).strip()]

    return {
        "answer": answer_text,
        "confidence": confidence,
        "missing_info": missing,
    }


def _should_generate_follow_up(answer_json: Dict[str, Any], completeness_json: Dict[str, Any]) -> bool:
    answer_text = str(answer_json.get("answer", "")).strip().lower()
    if not answer_text or answer_text in {"unknown", "n/a", "none"}:
        return True
    missing_info = answer_json.get("missing_info") or []
    if isinstance(missing_info, list) and missing_info:
        return True
    completeness = str(completeness_json.get(
        "completeness", "")).strip().lower()
    return completeness == "low"


def _normalise_history(history: Sequence[Dict[str, Any]] | None) -> List[Dict[str, str]]:
    if not history:
        return []

    allowed_roles = {"user", "assistant", "system"}
    normalised: List[Dict[str, str]] = []

    for item in history:
        if item is None:
            continue
        if hasattr(item, "dict") and callable(getattr(item, "dict")):
            data = item.dict()
        elif isinstance(item, dict):
            data = item
        else:
            continue

        role = str(data.get("role", "")).strip().lower()
        content = str(data.get("content", "")).strip()
        if role not in allowed_roles or not content:
            continue

        normalised.append({"role": role, "content": content})

    if len(normalised) > MAX_HISTORY_MESSAGES:
        normalised = normalised[-MAX_HISTORY_MESSAGES:]

    return normalised


def _is_metadata_message(message: Dict[str, str]) -> bool:
    if message.get("role") != "system":
        return False
    content = message.get("content", "").strip()
    if not content:
        return False
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return False
    if not isinstance(data, dict):
        return False
    return any(key in data for key in METADATA_SYSTEM_KEYS)


def _filter_prompt_history(history: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    filtered: List[Dict[str, str]] = []
    for item in history:
        if _is_metadata_message(item):
            continue
        filtered.append(item)
    return filtered


def _latest_user_message(history: Sequence[Dict[str, str]] | None) -> str | None:
    if not history:
        return None

    for item in reversed(history):
        if item.get("role") != "user":
            continue
        content = item.get("content", "").strip()
        if content:
            return content

    return None


def _tokenise(text: str) -> set[str]:
    """Return a set of normalised word tokens used for overlap checks."""

    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {token for token in tokens if len(token) > 2}


def _question_answer_overlap(question: str, answer: str) -> float:
    question_tokens = _tokenise(question)
    answer_tokens = _tokenise(answer)
    if not question_tokens or not answer_tokens:
        return 0.0
    return len(question_tokens & answer_tokens) / float(len(question_tokens))


def _normalise_bias(value: Any) -> float:
    try:
        bias = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(bias):
        return 0.0
    return max(0.0, min(1.0, bias))


def _bias_applies(question: str, bias: float) -> bool:
    if bias <= 0.0:
        return False
    if bias >= 1.0:
        return True
    digest = hashlib.sha256(question.encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return value < bias


def _adjust_completeness_for_echo(
    question: str,
    answer_text: str,
    completeness_json: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool]:
    """Downgrade completeness when the answer merely restates the question."""

    cleaned_answer = answer_text.strip()
    if not cleaned_answer:
        return completeness_json, False

    overlap = _question_answer_overlap(question, cleaned_answer)
    if overlap < 0.65 or not _looks_like_question(cleaned_answer):
        return completeness_json, False

    updated = dict(completeness_json or {})
    updated["completeness"] = "low"
    gaps = list(updated.get("gaps") or [])
    note = "The answer repeated the question without adding new information."
    if note not in gaps:
        gaps.append(note)
    updated["gaps"] = gaps

    suggestions_raw = updated.get("enrichment_sources")
    if isinstance(suggestions_raw, list):
        suggestions = list(suggestions_raw)
    elif suggestions_raw:
        suggestions = [str(suggestions_raw)]
    else:
        suggestions = []
    updated["enrichment_sources"] = suggestions

    return updated, True


def _looks_like_question(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False

    if stripped.endswith("?"):
        return True

    if len(stripped) >= 20:
        return True

    lowered = stripped.lower()
    question_starters = (
        "who",
        "what",
        "where",
        "when",
        "why",
        "how",
        "can",
        "could",
        "would",
        "should",
        "is",
        "are",
        "do",
        "does",
        "did",
        "please",
    )
    return any(lowered.startswith(prefix) for prefix in question_starters)


def _contains_reasoning_keyword(text: str) -> bool:
    lowered = text.lower()
    for keyword in REASONING_KEYWORDS:
        if keyword in lowered:
            return True
    return False


def _contains_research_keyword(text: str) -> bool:
    lowered = text.lower()
    for keyword in RESEARCH_KEYWORDS:
        if keyword in lowered:
            return True
    return False


def _detect_reasoning_intent(
    question: str,
    history: Sequence[Dict[str, str]] | None,
) -> bool:
    """Return True when the latest turn clearly asks for derivations/calculations."""

    if _contains_reasoning_keyword(question):
        return True

    if not history:
        return False

    metadata = _latest_system_metadata(history)
    follow_up_pending = bool(metadata.get("follow_up_pending"))
    if not follow_up_pending:
        return False

    recent_user_messages: List[str] = []
    for item in reversed(history):
        if item.get("role") != "user":
            continue
        content = item.get("content", "").strip()
        if not content:
            continue
        recent_user_messages.append(content)
        if len(recent_user_messages) >= 2:
            break

    for message in recent_user_messages:
        if _contains_reasoning_keyword(message):
            return True

    return False


def _detect_research_mode(
    question: str,
    history: Sequence[Dict[str, str]] | None,
) -> bool:
    """Return True when the user expects agent-like research synthesis."""

    if _contains_research_keyword(question):
        return True

    metadata = _latest_system_metadata(history or [])
    if metadata.get("research_mode"):
        return True

    if not history:
        return False

    recent_user_messages: List[str] = []
    for item in reversed(history):
        if item.get("role") != "user":
            continue
        content = item.get("content", "").strip()
        if not content:
            continue
        recent_user_messages.append(content)
        if len(recent_user_messages) >= 3:
            break

    for message in recent_user_messages:
        if _contains_research_keyword(message):
            return True

    return False


def _normalise_research_plan(raw: Any) -> Dict[str, List[str]] | None:
    if not isinstance(raw, dict):
        return None

    plan: Dict[str, List[str]] = {}

    for key, _ in RESEARCH_PLAN_KEYS:
        if key not in raw:
            continue
        value = raw.get(key)
        items: List[str] = []
        if isinstance(value, list):
            for item in value:
                text = re.sub(r"\s+", " ", str(item)).strip()
                if text:
                    items.append(text)
        elif isinstance(value, dict):
            for sub_key, sub_value in value.items():
                combined = f"{sub_key}: {sub_value}"
                text = re.sub(r"\s+", " ", combined).strip()
                if text:
                    items.append(text)
        elif isinstance(value, str):
            text = re.sub(r"\s+", " ", value).strip()
            if text:
                items.append(text)
        if items:
            plan[key] = items[:6]

    return plan or None


def _generate_research_plan(
    question: str,
    standalone_question: str,
    context_entries: Sequence[ContextEntry],
    context_text: str,
    history_text: str,
    graph_info: Dict[str, Any] | None,
    history: Sequence[Dict[str, str]] | None,
) -> Dict[str, List[str]] | None:
    payload: Dict[str, Any] = {
        "question": question,
        "standalone_question": standalone_question,
        "context": list(context_entries),
        "context_text": context_text,
        "history_text": history_text,
        "conversation": list(history or []),
    }
    if graph_info:
        payload["knowledge_graph"] = graph_info

    prompt = (
        "Synthesize a research plan that will help the assistant craft a thoughtful answer.\n\n"
        f"Payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Respond strictly with JSON following the instructed schema."
    )

    try:
        plan_json = ask_json(RESEARCH_PLANNER_SYSTEM_PROMPT, prompt)
    except Exception:
        return None

    return _normalise_research_plan(plan_json)


def _rewrite_question(
    question: str,
    history: Sequence[Dict[str, str]] | None,
) -> Tuple[str, bool, str | None]:
    if not history:
        return question, False, None

    payload = {
        "question": question,
        "history": list(history),
    }

    previous_user_question = _latest_user_message(history)

    prompt = (
        "Rewrite the user's latest question so it can be answered without reading the previous conversation. "
        "Preserve intent and important qualifiers. If no rewrite is needed, return the original question.\n\n"
        f"Payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Respond strictly with JSON using the schema {\"rewritten_question\": string, \"changed\": boolean, \"justification\": string}."
    )

    try:
        rewrite_json = ask_json(QUESTION_REWRITE_SYSTEM_PROMPT, prompt)
    except Exception:
        return question, False, None

    candidate = str(rewrite_json.get(
        "rewritten_question", "")).strip()
    if not candidate:
        candidate = question
    changed = bool(rewrite_json.get("changed", False))
    if not changed and candidate.lower() != question.lower():
        changed = True
    justification = str(rewrite_json.get("justification", "")).strip() or None

    question_tokens = _tokenise(question)
    candidate_tokens = _tokenise(candidate)
    previous_tokens = _tokenise(previous_user_question) if previous_user_question else set()

    overlap_ratio = 1.0
    if question_tokens:
        overlap_ratio = (
            len(question_tokens & candidate_tokens) / float(len(question_tokens))
            if candidate_tokens
            else 0.0
        )

    if (
        question_tokens
        and overlap_ratio < 0.5
        and candidate_tokens
        and (not question_tokens & candidate_tokens)
        and candidate_tokens.issubset(previous_tokens)
    ):
        candidate = question
        changed = False
        justification = (
            justification
            or "Fell back to the user's latest wording because the rewrite ignored new details."
        )

    if (
        previous_user_question
        and candidate.lower() == previous_user_question.lower()
        and candidate.lower() != question.lower()
        and _looks_like_question(question)
    ):
        candidate = question
        changed = False
        justification = (
            justification
            or "Treated the latest user turn as a new standalone question."
        )

    return candidate, changed, justification


def _build_follow_up_payload(
    question: str,
    answer_json: Dict[str, Any],
    completeness_json: Dict[str, Any],
    context_entries: Sequence[ContextEntry],
    history: Sequence[Dict[str, str]] | None,
    standalone_question: str,
    context_text: str | None,
    history_text: str | None,
    graph_info: Dict[str, Any] | None,
) -> Dict[str, Any] | None:
    payload: Dict[str, Any] = {
        "question": question,
        "standalone_question": standalone_question,
        "answer": answer_json,
        "completeness": completeness_json,
        "context": list(context_entries),
        "history": list(history or []),
    }
    if context_text:
        payload["context_text"] = context_text
    if history_text:
        payload["history_text"] = history_text
    if graph_info:
        payload["knowledge_graph"] = graph_info

    prompt = (
        "Decide whether a clarifying follow-up is needed using the payload below.\n\n"
        f"Payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Respond strictly with JSON."
    )

    try:
        follow_up_json = ask_json(FOLLOWUP_SYSTEM_PROMPT, prompt)
    except Exception as exc:
        return {
            "should_ask": True,
            "questions": [
                "Could you provide more specific details so I can improve the answer?",
            ],
            "justification": f"LLM error when generating follow-up: {exc}",
        }

    should_ask = bool(follow_up_json.get("should_ask"))
    if not should_ask:
        return {
            "should_ask": False,
            "questions": [],
            "justification": str(follow_up_json.get("justification", "")),
        }

    questions = follow_up_json.get("questions") or []
    if not isinstance(questions, list):
        questions = [str(questions)]
    normalised_questions = [str(item).strip()
                            for item in questions if str(item).strip()]
    if not normalised_questions:
        normalised_questions = [
            "Could you clarify the parts of the question that are most important to you?",
        ]

    justification = str(follow_up_json.get("justification", "")).strip()

    return {
        "should_ask": True,
        "questions": normalised_questions,
        "justification": justification,
    }


def retrieve_and_answer(
    question: str,
    history: Sequence[Dict[str, Any]] | None = None,
    callback: Callback | None = None,
    *,
    _allow_auto_enrich: bool = True,
    _emit_start: bool = True,
    _extra_context: Sequence[ContextEntry] | None = None,
) -> Dict[str, Any]:
    if _emit_start:
        _emit(
            callback,
            type="status",
            stage="start",
            message="Received question.",
            question=question,
        )
    normalised_history = _normalise_history(history)
    prompt_history = _filter_prompt_history(normalised_history)
    derivation_requested = _detect_reasoning_intent(
        question, normalised_history)
    research_mode = _detect_research_mode(question, normalised_history)
    standalone_question, rewrite_changed, rewrite_reason = _rewrite_question(
        question, prompt_history
    )
    search_question = standalone_question or question

    feedback_hint_raw = feedback_hint_for_question(search_question)
    feedback_hint = copy.deepcopy(feedback_hint_raw) if feedback_hint_raw else None
    vector_top_k = 4
    applied_adjustments: List[str] = []
    if feedback_hint:
        adjustments = feedback_hint.get("adjustments") or {}
        candidate_top_k = adjustments.get("vector_top_k")
        try:
            candidate_top_k_int = int(candidate_top_k)
        except (TypeError, ValueError):
            candidate_top_k_int = None
        if candidate_top_k_int and candidate_top_k_int > vector_top_k:
            vector_top_k = candidate_top_k_int
            applied_adjustments.append(f"vector_top_k={vector_top_k}")

        bias = _normalise_bias(adjustments.get("research_mode_bias"))
        if adjustments.get("force_research_mode"):
            if not research_mode:
                applied_adjustments.append("research_mode=forced")
            research_mode = True
        elif bias > 0.0 and _bias_applies(search_question, bias):
            if not research_mode:
                applied_adjustments.append(f"research_mode_bias={bias:.2f}")
            research_mode = True

        if applied_adjustments:
            feedback_hint.setdefault("applied", applied_adjustments)
        _emit(
            callback,
            type="feedback",
            stage="strategy",
            message=f"Applied feedback-informed strategy adjustments. {feedback_hint}",
            feedback_hint=feedback_hint,
        )

    rewrite_message = (
        "Rewrote question for standalone retrieval"
        if rewrite_changed
        else "Standalone question unchanged"
    )
    _emit(
        callback,
        type="rewrite",
        stage="rewrite",
        message=f"{rewrite_message}: {search_question}",
        original_question=question,
        standalone_question=search_question,
        changed=rewrite_changed,
        justification=rewrite_reason,
    )

    vector_nodes = _retrieve_nodes(search_question, top_k=vector_top_k)
    kg_nodes, kg_summary, kg_triplets = _query_knowledge_graph(search_question)
    combined_nodes = _dedupe_nodes(list(vector_nodes) + list(kg_nodes))

    context_entries = _build_context(combined_nodes)
    context_entries = list(context_entries[:MAX_CONTEXT_ENTRIES])
    if _extra_context:
        context_entries.extend(list(_extra_context))

    context_stats = _context_statistics(combined_nodes)

    if kg_summary:
        summary_excerpt = re.sub(r"\s+", " ", kg_summary).strip()
        if len(summary_excerpt) > 600:
            summary_excerpt = summary_excerpt[:600] + "…"
        context_entries.append(
            ContextEntry(
                rank=0,
                score=1.0,
                source="knowledge_graph:summary",
                excerpt=summary_excerpt,
            )
        )

    context_entries = _normalise_entries(context_entries)
    context_text = _format_context_text(context_entries)
    history_text = _format_history_text(prompt_history)
    context_preview = _format_context_preview(context_entries)
    context_sources = [entry.get("source", "unknown")
                       for entry in context_entries]

    _emit(
        callback,
        type="retrieval",
        stage="retrieval",
        message=f"Retrieved {len(context_entries)} context entries.",
        context_preview=context_preview,
        sources=context_sources,
        context_stats=context_stats,
    )

    graph_info: Dict[str, Any] = {}
    if kg_summary:
        graph_info["summary"] = kg_summary
    if kg_triplets:
        graph_info["triplets"] = kg_triplets

    if graph_info:
        _emit(
            callback,
            type="knowledge_graph",
            stage="retrieval",
            message=f"Merged knowledge-graph insights. {graph_info}",
            knowledge_graph=graph_info,
        )

    prompt_payload: Dict[str, Any] = {
        "question": question,
        "standalone_question": search_question,
        "context": context_entries,
        "context_text": context_text,
        "context_preview": context_preview,
        "context_stats": context_stats,
        "conversation": prompt_history,
        "history_text": history_text,
    }
    if feedback_hint:
        prompt_payload["feedback_hint"] = feedback_hint
    if derivation_requested:
        prompt_payload["derivation_requested"] = True
        prompt_payload["reasoning_notes"] = (
            "User explicitly asked for derivations/calculations. Combine context facts with cautious "
            "domain knowledge or logical steps, explain the reasoning, and label any assumptions."
        )
    if research_mode:
        prompt_payload["research_mode"] = True
    if graph_info:
        prompt_payload["knowledge_graph"] = graph_info

    research_plan: Dict[str, List[str]] | None = None
    if research_mode:
        research_plan = _generate_research_plan(
            question,
            search_question,
            context_entries,
            context_text,
            history_text,
            graph_info,
            prompt_history,
        )
        if research_plan:
            prompt_payload["research_plan"] = research_plan
            _emit(
                callback,
                type="status",
                stage="research",
                message="Research planner prepared investigation notes.",
            )

    hints: List[str] = []
    if derivation_requested:
        hints.append(
            "The user expects you to perform step-by-step derivations or calculations when needed. "
            "Use the payload as grounding, incorporate well-established domain knowledge sparingly, "
            "and clearly mark assumptions beyond the retrieved snippets."
        )
    if research_mode:
        hints.append(
            "Operate in research mode: synthesize the retrieved context like an investigator, weave in "
            "the research_plan objectives and evidence when provided, relate insights back to prior "
            "conversation turns, and highlight remaining gaps with suggested follow-ups."
        )
    if feedback_hint:
        hints.append(
            feedback_hint.get(
                "reason",
                "Incorporate prior user feedback to refine this answer.",
            )
        )

    reasoning_hint = ""
    if hints:
        reasoning_hint = "\n\n".join(hints) + "\n\n"

    answer_prompt = (
        "Use the JSON payload below, which contains the user's question, an optional standalone "
        "rewrite, retrieved context entries, and any knowledge-graph notes. Base your answer strictly "
        "on that information.\n\n"
        f"Payload:\n{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}\n\n"
        f"{reasoning_hint}"
        "Respond strictly with JSON using the instructed schema."
    )
    _emit(
        callback,
        type="status",
        stage="answer",
        message="Generating grounded answer…",
    )
    try:
        answer_json = ask_json(ANSWER_SYSTEM_PROMPT, answer_prompt)
    except Exception as exc:
        answer_json = {
            "answer": "unknown",
            "confidence": 0.0,
            "missing_info": [f"LLM error: {exc}"],
        }

    answer_json = _normalise_answer_payload(answer_json)

    _emit(
        callback,
        type="answer",
        stage="answer",
        message=f"Answer model completed. {answer_json}",
        answer=answer_json,
    )

    completeness_payload = dict(prompt_payload)
    completeness_payload["proposed_answer"] = answer_json

    completeness_prompt = (
        "You evaluate whether the retrieved snippets are sufficient for the question shown. Use the "
        "JSON payload below.\n\n"
        f"Payload:\n{json.dumps(completeness_payload, ensure_ascii=False, indent=2)}\n\n"
        "Respond strictly with JSON."
    )
    _emit(
        callback,
        type="status",
        stage="completeness",
        message="Assessing completeness…",
    )
    try:
        completeness_json = ask_json(
            COMPLETENESS_SYSTEM_PROMPT, completeness_prompt)
    except Exception as exc:
        completeness_json = {
            "completeness": "low",
            "confidence": 0.0,
            "gaps": [f"LLM error: {exc}"],
            "enrichment_sources": [],
        }

    completeness_json, downgraded = _adjust_completeness_for_echo(
        search_question,
        str(answer_json.get("answer", "")),
        completeness_json,
    )
    _emit(
        callback,
        type="completeness",
        stage="completeness",
        message=f"Completeness check finished. {completeness_json}",
        completeness=completeness_json,
    )
    if downgraded:
        _emit(
            callback,
            type="status",
            stage="completeness",
            message="Completeness downgraded because the answer restated the question.",
        )

    follow_up: Dict[str, Any] | None = None
    if _should_generate_follow_up(answer_json, completeness_json):
        follow_up = _build_follow_up_payload(
            question,
            answer_json,
            completeness_json,
            context_entries,
            prompt_history,
            search_question,
            context_text if context_text else None,
            history_text if history_text else None,
            graph_info if graph_info else None,
        )

    if follow_up:
        _emit(
            callback,
            type="follow_up",
            stage="follow_up",
            message=f"Clarifying follow-up suggested. {follow_up}",
            follow_up=follow_up,
        )
    else:
        _emit(
            callback,
            type="follow_up",
            stage="follow_up",
            message="No follow-up questions required.",
            follow_up={"should_ask": False},
        )

    strategies = ["llamaindex_vector_search"]
    if kg_nodes or kg_summary or kg_triplets:
        strategies.append("knowledge_graph")

    rewrite_info: Dict[str, Any] | None = None
    if rewrite_changed or rewrite_reason:
        rewrite_info = {"changed": rewrite_changed}
        if rewrite_reason:
            rewrite_info["justification"] = rewrite_reason

    _emit(
        callback,
        type="status",
        stage="final",
        message="Assembling final response…",
    )

    result: Dict[str, Any] = {
        "question": question,
        "standalone_question": search_question,
        "answer": answer_json,
        "completeness": completeness_json,
        "sources": context_sources,
        "context_stats": context_stats,
        "context": context_entries,
        "context_preview": context_preview,
        "context_text": context_text or None,
        "history_text": history_text or None,
        "retrieval_strategy": " + ".join(strategies),
        "follow_up": follow_up,
        "rewrite": rewrite_info,
        "derivation_requested": derivation_requested,
        "research_mode": research_mode,
        "research_plan": research_plan,
    }
    if feedback_hint:
        result["feedback_hint"] = feedback_hint

    auto_metadata: Dict[str, Any] | None = None
    if _allow_auto_enrich:
        def auto_emit(message: str) -> None:
            _emit(
                callback,
                type="auto_enrich",
                stage="auto_enrich",
                message=message,
            )

        auto_metadata = maybe_auto_enrich(
            question,
            completeness_json,
            emit=auto_emit,
        )

        if auto_metadata and auto_metadata.get("status") == "fetched":
            summary_text = str(auto_metadata.get("summary") or "").strip()
            if summary_text:
                title = str(auto_metadata.get("title") or "").strip()
                if title:
                    summary_excerpt = f"{title}: {summary_text}"
                else:
                    summary_excerpt = summary_text
                source_label = str(auto_metadata.get("source") or "auto_enrichment")
                extra_entry = ContextEntry(
                    rank=0,
                    score=1.0,
                    source=f"auto_enrich:{source_label}",
                    excerpt=summary_excerpt,
                )
                _emit(
                    callback,
                    type="auto_enrich",
                    stage="auto_enrich",
                    message="Auto-enrichment summary ready. Re-running retrieval…",
                )
                refreshed = retrieve_and_answer(
                    question,
                    history,
                    callback,
                    _allow_auto_enrich=False,
                    _emit_start=False,
                    _extra_context=[extra_entry],
                )
                refreshed["auto_enrichment"] = auto_metadata
                return refreshed

    if auto_metadata:
        result["auto_enrichment"] = auto_metadata

    return result
