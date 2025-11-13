"""Helpers for persisting and loading LlamaIndex vector stores."""
from __future__ import annotations

from typing import Sequence

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import BaseNode

from . import config


def create_index(nodes: Sequence[BaseNode]) -> VectorStoreIndex:
    """Create and persist a `VectorStoreIndex` from *nodes*."""
    storage_context = StorageContext.from_defaults(persist_dir=str(config.PERSIST_DIR))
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
