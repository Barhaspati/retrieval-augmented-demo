"""Embedding utilities."""
from __future__ import annotations

from functools import lru_cache
from typing import Final

from langchain_community.embeddings import (
    FastEmbedEmbeddings,
    HuggingFaceEmbeddings,
    HuggingFaceHubEmbeddings,
    OllamaEmbeddings,
)
from langchain_core.embeddings import Embeddings

from . import config

_SUPPORTED_BACKENDS: Final = {
    "auto",
    "ollama",
    "fastembed",
    "huggingface",
    "huggingface-hub",
}


class OllamaUnavailable(RuntimeError):
    """Raised when the Ollama backend cannot be reached."""


class FastEmbedUnavailable(RuntimeError):
    """Raised when the FastEmbed backend cannot be loaded."""


class HuggingFaceUnavailable(RuntimeError):
    """Raised when the local HuggingFace backend cannot be loaded."""


def _ollama() -> OllamaEmbeddings:
    try:
        return OllamaEmbeddings(
            model=config.EMBEDDING_MODEL,
            base_url=config.OLLAMA_BASE_URL,
        )
    except (ConnectionError, TimeoutError, OSError) as exc:  # pragma: no cover - defensive
        raise OllamaUnavailable(
            "Ollama embeddings require a running Ollama server. "
            "Start Ollama (e.g. `ollama serve`) and ensure the model is pulled, "
            "or switch APP_EMBEDDING_BACKEND to another supported backend."
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise OllamaUnavailable(
            "Failed to initialize Ollama embeddings. Confirm the model name is valid "
            "and the Ollama service is reachable."
        ) from exc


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
        backend = "ollama"
    if backend == "ollama":
        return _ollama()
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
