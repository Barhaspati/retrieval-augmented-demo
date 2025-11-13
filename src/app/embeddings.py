"""Embedding utilities."""
from __future__ import annotations

from functools import lru_cache
from typing import Final

from langchain_community.embeddings import FastEmbedEmbeddings, HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings

from . import config

_SUPPORTED_BACKENDS: Final = {"fastembed", "huggingface"}


def _fastembed() -> FastEmbedEmbeddings:
    try:
        return FastEmbedEmbeddings(model_name=config.EMBEDDING_MODEL)
    except ValueError as exc:  # pragma: no cover - defensive
        raise RuntimeError(
            "FastEmbed could not load the configured model. "
            "Ensure the model name is supported (e.g. 'BAAI/bge-small-en-v1.5')."
        ) from exc


def _huggingface() -> HuggingFaceEmbeddings:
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


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Return a cached embedding function."""
    backend = config.EMBEDDING_BACKEND
    if backend == "fastembed":
        return _fastembed()
    if backend == "huggingface":
        return _huggingface()
    raise ValueError(
        f"Unsupported embedding backend '{backend}'. "
        f"Supported backends are: {', '.join(sorted(_SUPPORTED_BACKENDS))}."
    )
