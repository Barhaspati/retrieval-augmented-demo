"""Helpers for persisting and loading LlamaIndex vector stores."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import BaseNode

from . import config


def _has_existing_index(path: Path) -> bool:
    """Return True if *path* already contains a persisted index."""

    docstore = path / "docstore.json"
    index_store = path / "index_store.json"
    vector_store = path / "vector_store.json"
    return docstore.exists() and index_store.exists() and vector_store.exists()


def create_index(nodes: Sequence[BaseNode]) -> VectorStoreIndex:
    """Create or update and persist a `VectorStoreIndex` from *nodes*."""
    persist_dir = config.PERSIST_DIR
    persist_dir.mkdir(parents=True, exist_ok=True)

    if _has_existing_index(persist_dir):
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
        index = load_index_from_storage(storage_context)
        index.insert_nodes(nodes)
    else:
        storage_context = StorageContext.from_defaults()
        index = VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            show_progress=True,
        )

    # Persist the storage context associated with the index (which may contain
    # the freshly loaded state or brand new data) so subsequent runs can reuse
    # the updated embeddings and metadata.
    index.storage_context.persist(persist_dir=str(persist_dir))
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
