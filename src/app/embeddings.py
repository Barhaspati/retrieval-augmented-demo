"""Embedding utilities."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Final

from langchain_community.embeddings import (
    FastEmbedEmbeddings,
    HuggingFaceEmbeddings,
    HuggingFaceHubEmbeddings,
)
from langchain_core.embeddings import Embeddings

from . import config

logger = logging.getLogger(__name__)

_SUPPORTED_BACKENDS: Final = {"auto", "fastembed", "huggingface", "huggingface-hub"}


class FastEmbedUnavailable(RuntimeError):
    """Raised when the FastEmbed backend cannot be loaded."""


class HuggingFaceUnavailable(RuntimeError):
    """Raised when the local HuggingFace backend cannot be loaded."""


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
    except (ImportError, OSError) as exc:  # pragma: no cover - defensive
        raise HuggingFaceUnavailable(
            "HuggingFace embeddings rely on PyTorch. Install a CPU-only build "
            "with `pip install torch --index-url https://download.pytorch.org/whl/cpu` "
            "or switch to APP_EMBEDDING_BACKEND=huggingface-hub with a Hugging Face token."
        ) from exc


def _huggingface_hub() -> HuggingFaceHubEmbeddings:
    token = config.HUGGINGFACEHUB_API_TOKEN
    if not token:  # pragma: no cover - defensive
        raise RuntimeError(
            "HuggingFace Hub embeddings require HUGGINGFACEHUB_API_TOKEN to be set."
        )
    return HuggingFaceHubEmbeddings(
        model=config.EMBEDDING_MODEL,
        huggingfacehub_api_token=token,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Return a cached embedding function."""
    backend = config.EMBEDDING_BACKEND
    if backend == "auto":
        try:
            return _fastembed()
        except FastEmbedUnavailable as exc:
            logger.warning(
                "FastEmbed backend unavailable (%s); attempting HuggingFace fallback.",
                exc,
            )
        try:
            return _huggingface()
        except HuggingFaceUnavailable as exc:
            if config.HUGGINGFACEHUB_API_TOKEN:
                logger.warning(
                    "Local HuggingFace backend unavailable (%s); falling back to Hugging Face Hub.",
                    exc,
                )
                return _huggingface_hub()
            raise
    if backend == "fastembed":
        return _fastembed()
    if backend == "huggingface":
        return _huggingface()
    if backend == "huggingface-hub":
        return _huggingface_hub()
    raise ValueError(
        f"Unsupported embedding backend '{backend}'. "
        f"Supported backends are: {', '.join(sorted(_SUPPORTED_BACKENDS))}."
    )
