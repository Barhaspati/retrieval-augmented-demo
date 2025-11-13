"""Embedding utilities."""
from __future__ import annotations

from functools import lru_cache

from langchain_community.embeddings import HuggingFaceEmbeddings

from . import config


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached embedding function."""
    try:
        return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    except AttributeError as exc:  # pragma: no cover - defensive
        message = str(exc)
        if "dill" in message and "extend" in message:
            raise RuntimeError(
                "HuggingFace embeddings require dill>=0.3.6. "
                "Please upgrade dill (e.g. `pip install --upgrade dill`)."
            ) from exc
        raise
