"""Document ingestion pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, List, Optional
from uuid import uuid4

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from . import config
from .embeddings import get_embeddings
from .vectorstore import get_vectorstore
from .ollama_utils import OllamaTextEmbeddings


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".rst", ".py"}


StatusCallback = Callable[[str], None]
ProgressCallback = Callable[[int, int], None]


def _notify(callback: Optional[StatusCallback], message: str) -> None:
    """Send *message* to the provided status *callback*, if any."""
    if callback is None:
        return
    callback(message)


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


def _batched(documents: List[Document], size: int) -> Iterable[List[Document]]:
    """Yield *documents* in batches of *size*."""
    for start in range(0, len(documents), size):
        end = start + size
        yield documents[start:end]


def ingest_path(
    path: Path,
    *,
    status_callback: Optional[StatusCallback] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> int:
    """Ingest documents from *path* into the vector store."""
    _notify(status_callback, f"Scanning {path} for supported documents...")
    docs = list(iter_documents(path))
    if not docs:
        _notify(status_callback, "No documents matched the supported extensions.")
        return 0

    _notify(status_callback, f"Loaded {len(docs)} documents. Splitting into chunks...")
    chunks = chunk_documents(docs)
    _notify(status_callback, f"Created {len(chunks)} chunks. Updating vector store...")
    vectorstore = get_vectorstore()
    if not hasattr(vectorstore, "_collection"):
        raise RuntimeError("Vector store does not expose a raw collection API; upgrade langchain-community.")
    collection = vectorstore._collection
    total_chunks = len(chunks)
    _notify(status_callback, "Adding chunks to the vector store (this can take a while)...")

    if total_chunks and progress_callback is not None:
        progress_callback(0, total_chunks)

    batch_size = max(1, config.INGEST_BATCH_SIZE)
    total_batches = max(1, (total_chunks + batch_size - 1) // batch_size)
    embedding_fn = get_embeddings()
    uses_ollama_embeddings = isinstance(embedding_fn, OllamaTextEmbeddings)
    processed = 0
    for batch_index, batch in enumerate(_batched(chunks, batch_size), start=1):
        _notify(
            status_callback,
            f"Embedding batch {batch_index}/{total_batches} (size {len(batch)})...",
        )
        texts = [doc.page_content for doc in batch]
        metadatas = [doc.metadata for doc in batch]
        ids: List[str] = []
        embeddings: List[List[float]] = []

        if uses_ollama_embeddings:
            for doc_index, text in enumerate(texts, start=1):
                try:
                    embedding = embedding_fn.embed_documents([text])[0]
                except Exception as exc:  # pragma: no cover - surface embedding failures
                    raise RuntimeError(
                        f"Failed to embed chunk {processed + doc_index} with Ollama: {exc}"
                    ) from exc
                ids.append(str(uuid4()))
                embeddings.append(embedding)
                if progress_callback is not None:
                    progress_callback(processed + doc_index, total_chunks)
            processed += len(batch)
        else:
            try:
                embeddings = embedding_fn.embed_documents(texts)
            except Exception as exc:  # pragma: no cover - surface embedding failures
                raise RuntimeError(f"Failed to embed batch: {exc}") from exc
            ids = [str(uuid4()) for _ in batch]
            processed += len(batch)
            if progress_callback is not None:
                progress_callback(processed, total_chunks)
        _notify(
            status_callback,
            f"Writing batch {batch_index}/{total_batches} to the vector store...",
        )
        try:
            collection.add(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        except Exception as exc:  # pragma: no cover - defensive persistence
            raise RuntimeError(f"Failed to write batch to vector store: {exc}") from exc
        if progress_callback is not None:
            progress_callback(processed, total_chunks)

    _notify(status_callback, "Persisting vector store to disk...")
    vectorstore.persist()
    _notify(status_callback, "Ingestion complete.")
    return len(chunks)


def ingest_documents(
    path: str | None = None,
    *,
    status_callback: Optional[StatusCallback] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> int:
    """Public ingestion entry point."""
    target = Path(path) if path else config.DOCUMENTS_DIR
    if not target.exists():
        _notify(status_callback, f"Aborting ingestion. No documents found at {target}.")
        raise FileNotFoundError(f"No documents found at {target}")
    _notify(status_callback, f"Starting ingestion from {target}...")
    return ingest_path(
        target,
        status_callback=status_callback,
        progress_callback=progress_callback,
    )
