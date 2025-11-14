"""Helpers for persisting and loading LlamaIndex vector stores."""
from __future__ import annotations

from typing import Sequence

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import BaseNode

from . import config


def create_index(nodes: Sequence[BaseNode]) -> VectorStoreIndex:
    """Create and persist a `VectorStoreIndex` from *nodes*."""
    # When building a brand new index we construct the storage context without a
    # ``persist_dir``. Passing a path to ``from_defaults`` forces LlamaIndex to
    # load existing docstore/index metadata, which fails on the very first
    # ingestion because the JSON files are not present yet. Instead we create a
    # fresh context and only supply the persistence directory during the final
    # ``persist`` call.
    storage_context = StorageContext.from_defaults()
    index = VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)
    storage_context.persist(persist_dir=str(config.PERSIST_DIR))
    return index


def load_index() -> VectorStoreIndex:
    """Load a persisted `VectorStoreIndex`, raising if it is missing."""
    storage_context = StorageContext.from_defaults(persist_dir=str(config.PERSIST_DIR))
    try:
        return load_index_from_storage(storage_context)
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError(
            "No stored index found. Run `python -m app.cli ingest` to build the knowledge base."
        ) from exc


def upsert_nodes(nodes: Sequence[BaseNode]) -> VectorStoreIndex:
    """Add *nodes* to an existing index, creating one when necessary."""

    if not nodes:
        raise ValueError("No nodes provided for upsert.")

    try:
        storage_context = StorageContext.from_defaults(
            persist_dir=str(config.PERSIST_DIR)
        )
        index = load_index_from_storage(storage_context)
    except Exception:
        # Fall back to creating a brand new index when persistence is missing.
        return create_index(nodes)

    index.insert_nodes(list(nodes))
    storage_context.persist(persist_dir=str(config.PERSIST_DIR))
    return index
