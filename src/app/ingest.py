"""Document ingestion pipeline built on top of LlamaIndex."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SimpleNodeParser

from . import config
from .graphstore import create_knowledge_graph, upsert_knowledge_graph
from .llm import configure_llamaindex
from .vectorstore import create_index, upsert_nodes


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".rst", ".py"}


StatusCallback = Callable[[str], None]


def _notify(callback: Optional[StatusCallback], message: str) -> None:
    """Send *message* to the provided status *callback*, if any."""
    if callback is None:
        return
    callback(message)


def ingest_path(
    path: Path,
    *,
    status_callback: Optional[StatusCallback] = None,
) -> int:
    """Ingest documents from *path* into a persisted LlamaIndex."""
    configure_llamaindex()

    is_single_file = path.is_file()

    _notify(status_callback, f"Scanning {path} for supported documents...")
    if is_single_file:
        reader = SimpleDirectoryReader(
            input_files=[str(path)],
            required_exts=list(SUPPORTED_EXTENSIONS),
        )
    else:
        reader = SimpleDirectoryReader(
            input_dir=str(path),
            recursive=True,
            required_exts=list(SUPPORTED_EXTENSIONS),
        )
    documents = list(reader.load_data())
    if not documents:
        _notify(status_callback, "No documents matched the supported extensions.")
        return 0

    _notify(status_callback, f"Loaded {len(documents)} documents. Parsing into nodes...")
    parser = SimpleNodeParser.from_defaults(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    nodes = parser.get_nodes_from_documents(documents)
    if not nodes:
        _notify(status_callback, "No text nodes were created from the loaded documents.")
        return 0

    if is_single_file:
        _notify(
            status_callback,
            f"Appending {len(nodes)} nodes to the existing vector index...",
        )
        upsert_nodes(nodes)
        _notify(status_callback, "Updating knowledge graph with new document...")
        upsert_knowledge_graph(documents)
    else:
        _notify(status_callback, f"Creating index with {len(nodes)} nodes using LlamaIndex...")
        create_index(nodes)

        _notify(status_callback, "Building knowledge graph from documents...")
        create_knowledge_graph(documents)
    _notify(status_callback, "Ingestion complete.")
    return len(nodes)


def ingest_documents(
    path: str | None = None,
    *,
    status_callback: Optional[StatusCallback] = None,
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
    )
