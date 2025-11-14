"""Helpers for persisting and loading the LlamaIndex knowledge graph."""
from __future__ import annotations

from typing import Sequence

from llama_index.core import KnowledgeGraphIndex, StorageContext, load_index_from_storage
from llama_index.core.graph_stores import SimpleGraphStore
from llama_index.core.schema import Document

from . import config


def _build_storage_context(*, for_persistence: bool = False) -> StorageContext:
    """Return a storage context configured for the knowledge graph.

    When *for_persistence* is ``True`` a fresh context is returned so LlamaIndex
    can write new metadata without attempting to load existing files.
    """

    if for_persistence:
        return StorageContext.from_defaults(graph_store=SimpleGraphStore())

    return StorageContext.from_defaults(
        persist_dir=str(config.KG_PERSIST_DIR),
        graph_store=SimpleGraphStore(),
    )


def create_knowledge_graph(documents: Sequence[Document]) -> KnowledgeGraphIndex:
    """Create and persist a ``KnowledgeGraphIndex`` from *documents*."""

    storage_context = _build_storage_context(for_persistence=True)
    index = KnowledgeGraphIndex.from_documents(
        list(documents),
        storage_context=storage_context,
        max_triplets_per_chunk=config.KG_MAX_TRIPLETS_PER_CHUNK,
        show_progress=True,
    )
    try:
        index.index_struct.index_id = config.KG_INDEX_ID
    except AttributeError:
        # ``index_struct`` may change upstream; ignore if we cannot set it.
        pass
    storage_context.persist(persist_dir=str(config.KG_PERSIST_DIR))
    return index


def load_knowledge_graph() -> KnowledgeGraphIndex:
    """Load the persisted knowledge graph index, raising if it is missing."""

    storage_context = _build_storage_context()
    try:
        return load_index_from_storage(storage_context, index_id=config.KG_INDEX_ID)
    except Exception:
        try:
            return load_index_from_storage(storage_context)
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                "No knowledge graph found. Run the ingestion pipeline to build it."
            ) from exc


def upsert_knowledge_graph(documents: Sequence[Document]) -> KnowledgeGraphIndex:
    """Add *documents* to the persisted knowledge graph, creating it if needed."""

    docs = list(documents)
    if not docs:
        raise ValueError("No documents provided for knowledge graph upsert.")

    try:
        index = load_knowledge_graph()
    except RuntimeError:
        return create_knowledge_graph(docs)

    index.insert(docs)
    index.storage_context.persist(persist_dir=str(config.KG_PERSIST_DIR))
    return index
