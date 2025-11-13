"""Retrieval and answer synthesis pipeline using LlamaIndex."""
from __future__ import annotations

import json
import re
import statistics
from typing import Any, Dict, Iterable, List, Tuple, TypedDict

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import NodeWithScore

from .llm import ANSWER_SYSTEM_PROMPT, COMPLETENESS_SYSTEM_PROMPT
from .llm import ask_json, configure_llamaindex
from .vectorstore import load_index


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


def _build_context(nodes: List[NodeWithScore]) -> Tuple[List[ContextEntry], str]:
    entries: List[ContextEntry] = []
    formatted_preview: List[str] = []
    for idx, node_with_score in enumerate(nodes, start=1):
        metadata = node_with_score.node.metadata or {}
        source = metadata.get("file_path") or metadata.get("source") or "unknown"
        raw_text = _node_text(node_with_score).strip()
        single_line = re.sub(r"\s+", " ", raw_text)
        excerpt = single_line[:600] + ("…" if len(single_line) > 600 else "")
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


def _retrieve_nodes(question: str) -> List[NodeWithScore]:
    configure_llamaindex()
    index = load_index()
    retriever: VectorIndexRetriever = index.as_retriever(similarity_top_k=4)
    return list(retriever.retrieve(question))


def _expected_topics(question: str) -> List[str]:
    pattern = re.compile(r"challenge\s*(\d+)", re.IGNORECASE)
    matches = {f"challenge {match}" for match in pattern.findall(question)}
    return sorted(matches)


def _aggregate_text(entries: Iterable[ContextEntry]) -> str:
    return " ".join(entry.get("excerpt", "") for entry in entries).lower()


def retrieve_and_answer(question: str) -> Dict[str, Any]:
    """Run the retrieval pipeline and return structured outputs."""
    nodes = _retrieve_nodes(question)
    context_entries, context_preview = _build_context(nodes)
    context_stats = _context_statistics(nodes)

    context_sources = [entry.get("source", "unknown") for entry in context_entries]

    payload = {
        "question": question,
        "context": context_entries,
        "context_preview": context_preview,
    }

    answer_prompt = (
        "You are given a JSON payload containing a business question and snippets "
        "retrieved from the knowledge base. Each snippet is an excerpt; do not "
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

    expected_topics = _expected_topics(question)
    if expected_topics:
        aggregated_text = _aggregate_text(context_entries)
        missing = [topic for topic in expected_topics if topic not in aggregated_text]
        if missing:
            missing_notes = [f"No supporting excerpts retrieved for {topic}." for topic in missing]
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

    return {
        "question": question,
        "answer": answer_json,
        "completeness": completeness_json,
        "sources": context_sources,
        "context_stats": context_stats,
        "context": context_entries,
        "context_preview": context_preview,
        "retrieval_strategy": "llamaindex_vector_search",
    }
