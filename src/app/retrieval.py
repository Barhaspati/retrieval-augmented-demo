"""Retrieval and answer synthesis pipeline using LlamaIndex."""
from __future__ import annotations

import statistics
from typing import Any, Dict, List

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import NodeWithScore

from .llm import ANSWER_SYSTEM_PROMPT, COMPLETENESS_SYSTEM_PROMPT
from .llm import ask_json, configure_llamaindex
from .vectorstore import load_index


def _format_context(nodes: List[NodeWithScore]) -> str:
    formatted: List[str] = []
    for idx, node_with_score in enumerate(nodes, start=1):
        node = node_with_score.node
        metadata = node.metadata or {}
        source = metadata.get("file_path") or metadata.get("source") or "unknown"
        content_getter = getattr(node, "get_content", None)
        if callable(content_getter):
            raw_text = content_getter()
        else:
            raw_text = getattr(node, "text", "")
        snippet = raw_text.strip().replace("\n", " ")
        snippet = snippet[:400] + ("…" if len(snippet) > 400 else "")
        formatted.append(f"[{idx}] Source: {source}\n{snippet}")
    return "\n\n".join(formatted)


def _context_statistics(nodes: List[NodeWithScore]) -> Dict[str, Any]:
    if not nodes:
        return {"document_count": 0, "avg_score": 0.0, "total_chars": 0}
    scores = [node_with_score.score or 0.0 for node_with_score in nodes]
    total_chars = 0
    for node_with_score in nodes:
        node = node_with_score.node
        content_getter = getattr(node, "get_content", None)
        if callable(content_getter):
            text = content_getter()
        else:
            text = getattr(node, "text", "")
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


def retrieve_and_answer(question: str) -> Dict[str, Any]:
    """Run the retrieval pipeline and return structured outputs."""
    nodes = _retrieve_nodes(question)
    context = _format_context(nodes) if nodes else "No documents retrieved."
    context_stats = _context_statistics(nodes)

    context_sources = []
    for node_with_score in nodes:
        node = node_with_score.node
        metadata = node.metadata or {}
        source = metadata.get("file_path") or metadata.get("source") or "unknown"
        context_sources.append(source)

    answer_prompt = (
        f"Question: {question}\n\n"
        f"Context:\n{context}\n\n"
        "Respond strictly with JSON."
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
        f"Question: {question}\n"
        f"Context statistics: {context_stats}\n"
        f"Context snippets:\n{context}\n\n"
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

    return {
        "question": question,
        "answer": answer_json,
        "completeness": completeness_json,
        "sources": context_sources,
        "context_stats": context_stats,
        "retrieval_strategy": "llamaindex_vector_search",
    }
