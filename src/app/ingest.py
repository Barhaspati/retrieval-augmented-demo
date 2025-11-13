"""Document ingestion pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from . import config
from .vectorstore import get_vectorstore


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".rst", ".py"}


def load_document(path: Path) -> Document:
    """Load a single document from disk."""
    text = path.read_text(encoding="utf-8")
    metadata = {"source": str(path.relative_to(config.BASE_DIR))}
    return Document(page_content=text, metadata=metadata)


def iter_documents(path: Path) -> Iterable[Document]:
    """Yield supported documents from *path*."""
    files: Iterable[Path]
    if path.is_dir():
        files = sorted(
            p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        files = [path]
    for file_path in files:
        yield load_document(file_path)


def chunk_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def ingest_path(path: Path) -> int:
    """Ingest documents from *path* into the vector store."""
    docs = list(iter_documents(path))
    if not docs:
        return 0

    chunks = chunk_documents(docs)
    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    vectorstore.persist()
    return len(chunks)


def ingest_documents(path: str | None = None) -> int:
    """Public ingestion entry point."""
    target = Path(path) if path else config.DOCUMENTS_DIR
    if not target.exists():
        raise FileNotFoundError(f"No documents found at {target}")
    return ingest_path(target)
