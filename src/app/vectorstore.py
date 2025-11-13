"""Vector store helpers."""
from __future__ import annotations

from langchain_community.vectorstores import Chroma
from chromadb.config import Settings

from . import config
from .embeddings import get_embeddings


def get_vectorstore() -> Chroma:
    """Return a persistent Chroma vector store."""
    return Chroma(
        collection_name=config.CHROMA_COLLECTION,
        persist_directory=str(config.PERSIST_DIR),
        embedding_function=get_embeddings(),
        client_settings=Settings(anonymized_telemetry=False),
    )
