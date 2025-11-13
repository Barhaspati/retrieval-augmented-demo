"""Configuration helpers for the RAG demo application."""
from __future__ import annotations

from pathlib import Path
import os


BASE_DIR = Path(os.getenv("APP_BASE_DIR", Path(__file__).resolve().parent.parent))
DATA_DIR = Path(os.getenv("APP_DATA_DIR", BASE_DIR / "data"))
DOCUMENTS_DIR = Path(os.getenv("APP_DOCUMENTS_DIR", BASE_DIR / "documents"))
PERSIST_DIR = Path(os.getenv("APP_PERSIST_DIR", BASE_DIR / "storage"))
CHROMA_COLLECTION = os.getenv("APP_CHROMA_COLLECTION", "rag_documents")
EMBEDDING_BACKEND = os.getenv("APP_EMBEDDING_BACKEND", "auto").lower()
EMBEDDING_MODEL = os.getenv("APP_EMBEDDING_MODEL", "nomic-embed-text")
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
CHUNK_SIZE = int(os.getenv("APP_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("APP_CHUNK_OVERLAP", "200"))
INGEST_BATCH_SIZE = int(os.getenv("APP_INGEST_BATCH_SIZE", "8"))
LLM_BACKEND = os.getenv("APP_LLM_BACKEND", "ollama").lower()
DEFAULT_MODEL = os.getenv("APP_MODEL", "qwen2:1.5b")
OLLAMA_BASE_URL = os.getenv("APP_OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CONNECT_TIMEOUT = float(os.getenv("APP_OLLAMA_CONNECT_TIMEOUT", "5"))
OLLAMA_REQUEST_TIMEOUT = float(os.getenv("APP_OLLAMA_REQUEST_TIMEOUT", "60"))


for directory in (DATA_DIR, DOCUMENTS_DIR, PERSIST_DIR):
    directory.mkdir(parents=True, exist_ok=True)
