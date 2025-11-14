"""Configuration helpers for the RAG demo application."""
from __future__ import annotations

from pathlib import Path
import os


BASE_DIR = Path(os.getenv("APP_BASE_DIR", Path(__file__).resolve().parent.parent))
DATA_DIR = Path(os.getenv("APP_DATA_DIR", BASE_DIR / "data"))
DOCUMENTS_DIR = Path(os.getenv("APP_DOCUMENTS_DIR", BASE_DIR / "documents"))
AUTO_ENRICH_DIR = Path(
    os.getenv("APP_AUTO_ENRICH_DIR", DOCUMENTS_DIR / "auto_enrichment")
)
AUTO_ENRICH_USER_AGENT = os.getenv(
    "APP_AUTO_ENRICH_USER_AGENT",
    "wand-ai-challenge-bot/1.0 (+https://github.com/wandb/wand-ai-challange)",
)
PERSIST_DIR = Path(os.getenv("APP_PERSIST_DIR", BASE_DIR / "storage"))
KG_PERSIST_DIR = Path(os.getenv("APP_KG_PERSIST_DIR", PERSIST_DIR / "knowledge_graph"))
FEEDBACK_DIR = Path(os.getenv("APP_FEEDBACK_DIR", DATA_DIR / "feedback"))
EMBEDDING_MODEL = os.getenv("APP_EMBEDDING_MODEL", "nomic-embed-text")
CHUNK_SIZE = int(os.getenv("APP_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("APP_CHUNK_OVERLAP", "200"))
DEFAULT_MODEL = os.getenv("APP_MODEL", "gemma3:4b")
OLLAMA_TEMPERATURE = float(os.getenv("APP_OLLAMA_TEMPERATURE", "0.6"))
OLLAMA_BASE_URL = os.getenv("APP_OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CONNECT_TIMEOUT = float(os.getenv("APP_OLLAMA_CONNECT_TIMEOUT", "5"))
OLLAMA_REQUEST_TIMEOUT = float(os.getenv("APP_OLLAMA_REQUEST_TIMEOUT", "60"))
KG_INDEX_ID = os.getenv("APP_KG_INDEX_ID", "knowledge-graph")
KG_MAX_TRIPLETS_PER_CHUNK = int(os.getenv("APP_KG_MAX_TRIPLETS_PER_CHUNK", "20"))
try:
    FEEDBACK_INFLUENCE = float(os.getenv("APP_FEEDBACK_INFLUENCE", "0.5"))
except ValueError:
    FEEDBACK_INFLUENCE = 0.5
FEEDBACK_INFLUENCE = max(0.0, min(1.0, FEEDBACK_INFLUENCE))


for directory in (
    DATA_DIR,
    DOCUMENTS_DIR,
    AUTO_ENRICH_DIR,
    FEEDBACK_DIR,
    PERSIST_DIR,
    KG_PERSIST_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
