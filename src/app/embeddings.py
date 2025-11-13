"""Embedding utilities."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Final

from langchain_community.embeddings import FastEmbedEmbeddings, HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings

from . import config

logger = logging.getLogger(__name__)

_SUPPORTED_BACKENDS: Final = {"auto", "fastembed", "huggingface"}


class FastEmbedUnavailable(RuntimeError):
    """Raised when the FastEmbed backend cannot be loaded."""


def _fastembed() -> FastEmbedEmbeddings:
    try:
        return FastEmbedEmbeddings(model_name=config.EMBEDDING_MODEL)
    except ValueError as exc:  # pragma: no cover - defensive
        raise RuntimeError(
            "FastEmbed could not load the configured model. "
            "Ensure the model name is supported (e.g. 'BAAI/bge-small-en-v1.5')."
        ) from exc
    except (ImportError, OSError) as exc:  # pragma: no cover - defensive
        raise FastEmbedUnavailable(
            "FastEmbed dependencies are unavailable. "
            "Install the optional requirements or switch to the HuggingFace backend "
            "by setting APP_EMBEDDING_BACKEND=huggingface."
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
    if backend == "auto":
        try:
            return _fastembed()
        except FastEmbedUnavailable as exc:
            logger.warning("FastEmbed backend unavailable (%s); falling back to HuggingFace.", exc)
            return _huggingface()
    if backend == "fastembed":
        return _fastembed()
    if backend == "huggingface":
        return _huggingface()
    raise ValueError(
        f"Unsupported embedding backend '{backend}'. "
        f"Supported backends are: {', '.join(sorted(_SUPPORTED_BACKENDS))}."
    )
