"""Retrieval and answer synthesis pipeline using LlamaIndex."""
from __future__ import annotations

import json
import re
import statistics
from typing import Any, Dict, Iterable, List, Sequence, Tuple, TypedDict

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import NodeWithScore

from .knowledge import (
    available_challenge_numbers,
    build_comparison_payload,
    build_comparison_snippet,
    build_context_snippets,
    build_graph_summary,
    build_graph_triplets,
    build_payload as build_challenge_payload,
)
from .llm import (
    ANSWER_SYSTEM_PROMPT,
    COMPLETENESS_SYSTEM_PROMPT,
    FOLLOWUP_SYSTEM_PROMPT,
    QUESTION_REWRITE_SYSTEM_PROMPT,
)
from .llm import ask_json, configure_llamaindex
from .graphstore import load_knowledge_graph
from .vectorstore import load_index


MAX_CONTEXT_ENTRIES = 6
MAX_HISTORY_MESSAGES = 8

WINDOWS_PATH_RE = re.compile(r"([A-Za-z]:\\\\[^\s\"']+)")
POSIX_PATH_RE = re.compile(r"((?:/|~)[^\s\"']+)")


class ContextEntry(TypedDict, total=False):
    """Structured representation of a retrieved node excerpt."""

    rank: int
    score: float
    source: str
    excerpt: str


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
    }
    if lowered in short_phrases:
        return True
    apology_tokens = ("i am sorry", "sorry,", "cannot answer", "no relevant relationships")
    if any(token in lowered for token in apology_tokens):
        return True
    return False


def _build_context(nodes: List[NodeWithScore]) -> Tuple[List[ContextEntry], str]:
    entries: List[ContextEntry] = []
    formatted_preview: List[str] = []
    for idx, node_with_score in enumerate(nodes, start=1):
        metadata = node_with_score.node.metadata or {}
        source = metadata.get("file_path") or metadata.get("source") or "unknown"
        raw_text = _node_text(node_with_score).strip()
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
        formatted_preview.append(f"[{idx}] {source} (score={score:.3f})\n{excerpt}")
    return entries, "\n\n".join(formatted_preview)


def _format_context_preview(entries: List[ContextEntry]) -> str:
    parts: List[str] = []
    for idx, entry in enumerate(entries, start=1):
        score = float(entry.get("score", 0.0))
        parts.append(
            f"[{idx}] {entry.get('source', 'unknown')} (score={score:.3f})\n"
            f"{entry.get('excerpt', '')}"
        )
    return "\n\n".join(parts)


def _context_statistics(nodes: List[NodeWithScore]) -> Dict[str, Any]:
    if not nodes:
        return {"document_count": 0, "avg_score": 0.0, "total_chars": 0}
    scores = [node_with_score.score or 0.0 for node_with_score in nodes]
    total_chars = 0
    for node_with_score in nodes:
        text = _node_text(node_with_score)
        total_chars += len(text)
    return {
        "document_count": len(nodes),
        "avg_score": float(statistics.mean(scores)) if scores else 0.0,
        "min_score": float(min(scores)) if scores else 0.0,
        "max_score": float(max(scores)) if scores else 0.0,
        "total_chars": total_chars,
    }


def _normalise_filesystem_path(raw_path: str) -> str:
    cleaned = raw_path.strip()
    if not cleaned:
        return ""
    cleaned = cleaned.strip('"')
    cleaned = cleaned.strip("'")
    if not cleaned:
        return ""
    cleaned = cleaned.replace("\\\\", "\\")
    return cleaned


def _infer_os_from_path(path: str) -> str | None:
    if not path:
        return None
    if re.match(r"^[A-Za-z]:\\", path):
        return "Windows"
    if path.startswith("~"):
        return "Unix-like"
    if path.startswith("/"):
        return "Unix-like"
    return None


def _extract_location_hints(entries: Sequence[ContextEntry]) -> Tuple[List[Dict[str, str]], List[str]]:
    hints: List[Dict[str, str]] = []
    summary_lines: List[str] = []
    seen_paths: set[str] = set()

    for entry in entries:
        excerpt = str(entry.get("excerpt", ""))
        if not excerpt:
            continue
        matches = WINDOWS_PATH_RE.findall(excerpt) + POSIX_PATH_RE.findall(excerpt)
        if not matches:
            continue
        source = str(entry.get("source", "unknown")) or "unknown"
        for match in matches:
            normalised = _normalise_filesystem_path(match)
            if not normalised or normalised in seen_paths:
                continue
            seen_paths.add(normalised)
            os_hint = _infer_os_from_path(normalised)
            hint: Dict[str, str] = {"path": normalised, "source": source}
            if os_hint:
                hint["inferred_os"] = os_hint
                summary_lines.append(f"{normalised} (source: {source}, inferred OS: {os_hint})")
            else:
                summary_lines.append(f"{normalised} (source: {source})")
            hints.append(hint)

    return hints, summary_lines


def _retrieve_nodes(question: str) -> List[NodeWithScore]:
    configure_llamaindex()
    index = load_index()
    retriever: VectorIndexRetriever = index.as_retriever(similarity_top_k=4)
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


def _looks_relevant(text: str, expected_numbers: Sequence[int]) -> bool:
    lowered = text.lower()
    if "challenge" in lowered or "knowledge" in lowered:
        return True
    for number in expected_numbers:
        if f"challenge {number}" in lowered:
            return True
    tokens = re.findall(r"\w+", lowered)
    return len(tokens) >= 6


def _filter_triplets(triplets: List[str], expected_numbers: Sequence[int]) -> List[str]:
    if not triplets:
        return []
    filtered: List[str] = []
    for triplet in triplets:
        if _looks_relevant(triplet, expected_numbers):
            filtered.append(triplet)
    return filtered


def _query_knowledge_graph(
    question: str,
    expected_numbers: Sequence[int],
) -> Tuple[List[NodeWithScore], str | None, List[str]]:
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

    triplets: List[str] = []
    seen_triplets: set[str] = set()

    def _record(candidate: str) -> None:
        normalised = re.sub(r"\s+", " ", candidate).strip()
        if normalised and normalised not in seen_triplets:
            seen_triplets.add(normalised)
            triplets.append(normalised)

    for node_with_score in nodes:
        metadata = getattr(node_with_score.node, "metadata", {}) or {}
        raw_triplets = metadata.get("triplets") or metadata.get("relationships")
        if isinstance(raw_triplets, list):
            for item in raw_triplets:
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
                    _record(str(item))
        elif isinstance(raw_triplets, str):
            for line in raw_triplets.splitlines():
                _record(line)

        triplet_str = metadata.get("triplet_str")
        if isinstance(triplet_str, str):
            for line in triplet_str.splitlines():
                _record(line)

    if summary and (not _looks_relevant(summary, expected_numbers) or _is_low_value_text(summary)):
        summary = None

    filtered_triplets = _filter_triplets(triplets, expected_numbers)

    return nodes, summary, filtered_triplets


def _extract_challenge_numbers(question: str) -> List[int]:
    pattern = re.compile(r"chall[ae]nge\s*(\d+)", re.IGNORECASE)
    matches = {int(match) for match in pattern.findall(question) if match.isdigit()}
    return sorted(matches)


def _requested_challenges(question: str) -> List[int]:
    extracted = _extract_challenge_numbers(question)
    if extracted:
        return extracted
    lowered = question.lower()
    if "challenge" in lowered or "challange" in lowered:
        return available_challenge_numbers()
    return []


def _aggregate_text(entries: Iterable[ContextEntry]) -> str:
    return " ".join(entry.get("excerpt", "") for entry in entries).lower()


def _prioritise_expected_topics(
    entries: List[ContextEntry],
    expected_numbers: List[int],
) -> List[ContextEntry]:
    if not expected_numbers:
        return entries
    expected_labels = [f"challenge {number}" for number in expected_numbers]
    relevant: List[ContextEntry] = []
    others: List[ContextEntry] = []
    for entry in entries:
        excerpt = (entry.get("excerpt") or "").lower()
        if any(label in excerpt for label in expected_labels):
            relevant.append(entry)
        else:
            others.append(entry)
    if not relevant:
        return entries
    return relevant + others


def _append_challenge_context(
    entries: List[ContextEntry],
    challenge_numbers: List[int],
) -> Tuple[List[ContextEntry], Dict[str, object]]:
    if not challenge_numbers:
        return entries, {}

    snippets = build_context_snippets(challenge_numbers)
    challenge_payload = build_challenge_payload(challenge_numbers)
    comparison_payload = build_comparison_payload(challenge_numbers)

    knowledge_payload: Dict[str, object] = {"challenges": challenge_payload}
    if comparison_payload:
        knowledge_payload["comparison"] = comparison_payload

    augmented = list(entries)
    existing_sources = {entry.get("source") for entry in augmented}
    for number, snippet in zip(challenge_numbers, snippets):
        source_label = f"knowledge:challenge-{number}"
        if source_label in existing_sources:
            continue
        augmented.append(
            ContextEntry(
                rank=0,
                score=1.0,
                source=source_label,
                excerpt=snippet,
            )
        )
        existing_sources.add(source_label)

    comparison_snippet = build_comparison_snippet(challenge_numbers)
    if comparison_snippet:
        source_label = "knowledge:comparison"
        if source_label not in existing_sources:
            augmented.append(
                ContextEntry(
                    rank=0,
                    score=1.0,
                    source=source_label,
                    excerpt=comparison_snippet,
                )
            )
            existing_sources.add(source_label)

    return augmented, knowledge_payload


def _normalise_entries(entries: List[ContextEntry]) -> List[ContextEntry]:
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


def _should_generate_follow_up(
    answer_json: Dict[str, Any], completion_json: Dict[str, Any]
) -> bool:
    answer_text = str(answer_json.get("answer", "")).strip().lower()
    if not answer_text or answer_text in {"unknown", "n/a", "none"}:
        return True
    missing_info = answer_json.get("missing_info") or []
    if isinstance(missing_info, list) and missing_info:
        return True
    completeness = str(completion_json.get("completeness", "")).strip().lower()
    if completeness in {"low"}:
        return True
    return False


def _build_follow_up_payload(
    question: str,
    answer_json: Dict[str, Any],
    completeness_json: Dict[str, Any],
    knowledge_payload: Dict[str, Any] | None,
    history: Sequence[Dict[str, str]] | None,
    standalone_question: str,
) -> Dict[str, Any] | None:
    payload = {
        "question": question,
        "answer": answer_json,
        "completeness": completeness_json,
        "knowledge": knowledge_payload or {},
        "history": list(history or []),
        "standalone_question": standalone_question,
    }
    prompt = (
        "Decide whether a clarifying follow-up is needed using the payload below.\n\n"
        f"Payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Respond strictly with JSON."
    )
    try:
        follow_up_json = ask_json(FOLLOWUP_SYSTEM_PROMPT, prompt)
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {
            "should_ask": True,
            "questions": [
                "Could you provide more specific details so I can improve the answer?"
            ],
            "justification": f"LLM error when generating follow-up: {exc}",
        }

    try:
        should_ask = bool(follow_up_json.get("should_ask"))
    except Exception:  # pragma: no cover - defensive
        should_ask = True

    if not should_ask:
        return {
            "should_ask": False,
            "questions": [],
            "justification": str(follow_up_json.get("justification", "")),
        }

    questions = follow_up_json.get("questions") or []
    if not isinstance(questions, list):
        questions = [str(questions)]
    normalised_questions = [str(item).strip() for item in questions if str(item).strip()]
    if not normalised_questions:
        normalised_questions = [
            "Could you clarify the parts of the question that are most important to you?"
        ]

    justification = str(follow_up_json.get("justification", ""))

    return {
        "should_ask": True,
        "questions": normalised_questions,
        "justification": justification,
    }


def retrieve_and_answer(
    question: str,
    history: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Run the retrieval pipeline and return structured outputs."""

    normalised_history = _normalise_history(history)
    standalone_question, rewrite_changed, rewrite_reason = _rewrite_question(
        question, normalised_history
    )
    search_question = standalone_question or question

    requested_challenges = _requested_challenges(search_question)

    vector_nodes = _retrieve_nodes(search_question)
    kg_nodes, kg_summary, kg_triplets = _query_knowledge_graph(
        search_question, requested_challenges
    )
    combined_nodes = _dedupe_nodes(list(vector_nodes) + list(kg_nodes))

    context_entries, _ = _build_context(combined_nodes)
    context_stats = _context_statistics(combined_nodes)

    context_entries = _prioritise_expected_topics(context_entries, requested_challenges)
    context_entries = list(context_entries[:MAX_CONTEXT_ENTRIES])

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

    context_entries, knowledge_payload = _append_challenge_context(
        context_entries,
        requested_challenges,
    )

    location_hints, location_lines = _extract_location_hints(context_entries)
    if location_hints:
        knowledge_payload = dict(knowledge_payload or {})
        knowledge_payload["locations"] = location_hints
        summary = "Potential file locations:\n" + "\n".join(f"- {line}" for line in location_lines)
        context_entries.append(
            ContextEntry(
                rank=0,
                score=1.0,
                source="knowledge:locations",
                excerpt=summary,
            )
        )

    graph_payload: Dict[str, Any] = {}
    if kg_summary:
        graph_payload["summary"] = kg_summary
    if kg_triplets:
        graph_payload["triplets"] = kg_triplets

    if not graph_payload:
        fallback_summary = build_graph_summary(requested_challenges)
        fallback_triplets = build_graph_triplets(requested_challenges)
        if fallback_summary:
            graph_payload["summary"] = fallback_summary
        if fallback_triplets:
            graph_payload["triplets"] = fallback_triplets

    if graph_payload:
        knowledge_payload = dict(knowledge_payload or {})
        knowledge_payload["graph"] = graph_payload

    context_entries = _normalise_entries(context_entries)
    context_preview = _format_context_preview(context_entries)

    context_sources = [entry.get("source", "unknown") for entry in context_entries]

    payload = {
        "question": question,
        "standalone_question": search_question,
        "context": context_entries,
        "context_preview": context_preview,
        "knowledge": knowledge_payload,
        "conversation": normalised_history,
    }

    answer_prompt = (
        "You are given a JSON payload containing a business question and snippets "
        "retrieved from the knowledge base plus structured challenge summaries "
        "under the `knowledge` key. Each snippet is an excerpt; do not "
        "invent facts that are not present. Provide a precise and grounded "
        "answer, referencing every challenge that appears in the question.\n\n"
        f"Payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Respond strictly with JSON using the instructed schema."
    )
    try:
        answer_json = ask_json(ANSWER_SYSTEM_PROMPT, answer_prompt)
    except Exception as exc:  # pragma: no cover - defensive fallback
        answer_json = {
            "answer": "unknown",
            "confidence": 0.0,
            "missing_info": [f"LLM error: {exc}"],
        }

    completeness_prompt = (
        "You evaluate whether the retrieved snippets are sufficient for the "
        "question shown. Use the JSON payload below.\n\n"
        f"Payload:\n{json.dumps(payload | {'context_stats': context_stats}, ensure_ascii=False, indent=2)}\n\n"
        "Respond strictly with JSON."
    )
    try:
        completeness_json = ask_json(COMPLETENESS_SYSTEM_PROMPT, completeness_prompt)
    except Exception as exc:  # pragma: no cover - defensive fallback
        completeness_json = {
            "completeness": "low",
            "confidence": 0.0,
            "gaps": [f"LLM error: {exc}"],
            "enrichment_sources": [],
        }

    if requested_challenges:
        aggregated_text = _aggregate_text(context_entries)
        missing = [
            number
            for number in requested_challenges
            if f"challenge {number}" not in aggregated_text
        ]
        if missing:
            missing_notes = [
                f"No supporting excerpts retrieved for challenge {number}."
                for number in missing
            ]
            existing_gaps = set(answer_json.get("missing_info") or [])
            answer_json.setdefault("missing_info", [])
            for note in missing_notes:
                if note not in existing_gaps:
                    answer_json["missing_info"].append(note)
            try:
                if answer_json.get("confidence", 1.0) > 0.4:
                    answer_json["confidence"] = 0.4
            except (TypeError, ValueError):
                answer_json["confidence"] = 0.4

            completeness_json.setdefault("gaps", [])
            existing_gap_set = set(completeness_json["gaps"])
            for note in missing_notes:
                if note not in existing_gap_set:
                    completeness_json["gaps"].append(note)
            completeness_json["completeness"] = "low"

    follow_up: Dict[str, Any] | None = None
    if _should_generate_follow_up(answer_json, completeness_json):
        follow_up = _build_follow_up_payload(
            question,
            answer_json,
            completeness_json,
            knowledge_payload,
            normalised_history,
            search_question,
        )

    strategies = ["llamaindex_vector_search"]
    if kg_nodes or kg_summary:
        strategies.append("knowledge_graph")

    rewrite_info: Dict[str, Any] | None = None
    if rewrite_changed or rewrite_reason:
        rewrite_info = {"changed": rewrite_changed}
        if rewrite_reason:
            rewrite_info["justification"] = rewrite_reason

    return {
        "question": question,
        "standalone_question": search_question,
        "answer": answer_json,
        "completeness": completeness_json,
        "sources": context_sources,
        "context_stats": context_stats,
        "context": context_entries,
        "context_preview": context_preview,
        "retrieval_strategy": " + ".join(strategies),
        "follow_up": follow_up,
        "rewrite": rewrite_info,
    }
def _normalise_history(history: Sequence[Dict[str, Any]] | None) -> List[Dict[str, str]]:
    """Return a trimmed, serialisable history suitable for prompting."""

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


def _rewrite_question(
    question: str,
    history: Sequence[Dict[str, str]] | None,
) -> Tuple[str, bool, str | None]:
    """Rewrite *question* using conversational context when available."""

    if not history:
        return question, False, None

    payload = {
        "question": question,
        "history": list(history),
    }

    prompt = (
        "Rewrite the user's latest question so it can be answered without reading the"
        " previous conversation. Preserve intent and important qualifiers."
        " If no rewrite is needed, return the original question.\n\n"
        f"Payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Respond strictly with JSON using the schema "
        "{\"rewritten_question\": string, \"changed\": boolean, \"justification\": string}."
    )

    try:
        rewrite_json = ask_json(QUESTION_REWRITE_SYSTEM_PROMPT, prompt)
    except Exception:  # pragma: no cover - fall back to original question
        return question, False, None

    candidate = str(rewrite_json.get("rewritten_question", "")).strip()
    if not candidate:
        candidate = question

    changed = bool(rewrite_json.get("changed", False))
    if not changed and candidate.lower() != question.lower():
        changed = True

    justification = str(rewrite_json.get("justification", "")).strip() or None

    return candidate, changed, justification
