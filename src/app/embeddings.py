"""Embedding utilities built on top of LlamaIndex."""
from __future__ import annotations

from functools import lru_cache

from llama_index.embeddings.ollama import OllamaEmbedding

from . import config
from .ollama_utils import ensure_ollama_available


@lru_cache(maxsize=1)
def get_embed_model() -> OllamaEmbedding:
    """Return a cached Ollama embedding model for LlamaIndex."""
    ensure_ollama_available()
    return OllamaEmbedding(
        model_name=config.EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        request_timeout=config.OLLAMA_REQUEST_TIMEOUT,
    )
