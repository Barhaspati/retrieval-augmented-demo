"""Retrieval and answer synthesis pipeline."""
from __future__ import annotations

import statistics
from typing import Any, Dict, List, Tuple

from langchain.docstore.document import Document

from .llm import ask_json, get_chat_model
from .vectorstore import get_vectorstore

ANSWER_SYSTEM_PROMPT = """You are an expert analyst that answers questions using the provided context.
Return a JSON object with the following schema:
{
  "answer": string,  // clear and direct answer or "unknown"
  "confidence": number,  // value between 0 and 1
  "missing_info": string[]  // list of gaps required to answer fully, empty if none
}
Use only the supplied context. If the context does not include the answer, set "answer" to "unknown",
"confidence" to 0.0, and describe what is missing in "missing_info".
Respond with valid JSON only."""

COMPLETENESS_SYSTEM_PROMPT = """You evaluate the completeness of retrieved context for a question.
Given the retrieval statistics and snippets, respond with JSON of the form:
{
  "completeness": "high" | "medium" | "low",
  "confidence": number,  // 0-1 estimate of your judgement
  "gaps": string[],  // specific missing perspectives or details
  "enrichment_sources": string[]  // suggested locations or data types to gather next
}
Be concise and ground your evaluation in the provided statistics."""


class RetrievalResult(Dict[str, Any]):
    """Structured retrieval answer."""


def _format_context(documents: List[Document]) -> str:
    formatted = []
    for idx, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        snippet = doc.page_content.strip().replace("\n", " ")
        snippet = snippet[:400] + ("…" if len(snippet) > 400 else "")
        formatted.append(f"[{idx}] Source: {source}\n{snippet}")
    return "\n\n".join(formatted)


def _context_statistics(scored_docs: List[Tuple[Document, float]]) -> Dict[str, Any]:
    if not scored_docs:
        return {"document_count": 0, "avg_score": 0.0, "total_chars": 0}
    scores = [score for _, score in scored_docs]
    total_chars = sum(len(doc.page_content) for doc, _ in scored_docs)
    return {
        "document_count": len(scored_docs),
        "avg_score": float(statistics.mean(scores)),
        "min_score": float(min(scores)),
        "max_score": float(max(scores)),
        "total_chars": total_chars,
    }


def _fetch_collection_snapshot(vectorstore, limit: int) -> List[Document]:
    """Return up to *limit* raw documents from the underlying collection."""
    if not hasattr(vectorstore, "_collection"):
        return []

    collection = vectorstore._collection
    try:
        count = collection.count()
    except Exception:  # pragma: no cover - defensive
        return []

    if not count:
        return []

    try:
        raw = collection.get(include=["documents", "metadatas"], limit=min(limit, count))
    except Exception:  # pragma: no cover - defensive
        return []

    documents: List[str] = raw.get("documents") or []
    metadatas: List[Dict[str, Any]] = raw.get("metadatas") or [{}] * len(documents)
    fallback_docs: List[Document] = []
    for text, metadata in zip(documents, metadatas):
        if text is None:
            continue
        fallback_docs.append(Document(page_content=text, metadata=metadata or {}))
    return fallback_docs


def _run_similarity_search(question: str) -> Tuple[List[Tuple[Document, float]], str]:
    """Return documents paired with relevance scores, falling back if necessary."""
    vectorstore = get_vectorstore()
    strategy = "similarity_with_relevance"
    try:
        scored_docs = vectorstore.similarity_search_with_relevance_scores(question, k=4)
    except AttributeError:  # pragma: no cover - backend without scoring helper
        scored_docs = []

    if not scored_docs:
        fallback_docs = vectorstore.similarity_search(question, k=4)
        if fallback_docs:
            strategy = "similarity"
            scored_docs = [(doc, 0.0) for doc in fallback_docs]

    if not scored_docs:
        fallback_docs = _fetch_collection_snapshot(vectorstore, limit=4)
        if fallback_docs:
            strategy = "collection_snapshot"
            scored_docs = [(doc, 0.0) for doc in fallback_docs]

    return scored_docs, strategy


def retrieve_and_answer(question: str) -> Dict[str, Any]:
    """Run the retrieval pipeline and return structured outputs."""
    scored_docs, retrieval_strategy = _run_similarity_search(question)
    documents = [doc for doc, _ in scored_docs]

    context = _format_context(documents) if documents else "No documents retrieved."
    context_stats = _context_statistics(scored_docs)

    model = get_chat_model()
    answer_prompt = (
        f"Question: {question}\n\n"
        f"Context:\n{context}\n\n"
        "Respond strictly with JSON."
    )
    try:
        answer_json = ask_json(model, ANSWER_SYSTEM_PROMPT, answer_prompt)
    except Exception as exc:  # pragma: no cover - defensive fallback
        answer_json = {
            "answer": "unknown",
            "confidence": 0.0,
            "missing_info": [f"LLM error: {exc}"],
        }

    completeness_prompt = (
        "Question: "
        f"{question}\n"
        f"Context statistics: {context_stats}\n"
        f"Context snippets:\n{context}\n\n"
        "Respond strictly with JSON."
    )
    try:
        completeness_json = ask_json(model, COMPLETENESS_SYSTEM_PROMPT, completeness_prompt)
    except Exception as exc:  # pragma: no cover - defensive fallback
        completeness_json = {
            "completeness": "low",
            "confidence": 0.0,
            "gaps": [f"LLM error: {exc}"],
            "enrichment_sources": [],
        }

    sources = [doc.metadata.get("source", "unknown") for doc in documents]

    return {
        "question": question,
        "answer": answer_json,
        "completeness": completeness_json,
        "sources": sources,
        "context_stats": context_stats,
        "retrieval_strategy": retrieval_strategy,
    }
