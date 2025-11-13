"""Embedding utilities."""
from __future__ import annotations

from functools import lru_cache

from langchain.embeddings import HuggingFaceEmbeddings

from . import config


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached embedding function."""
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
