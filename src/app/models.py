"""Pydantic models shared across the application layers."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Incoming payload for question answering."""

    question: str = Field(..., min_length=3, description="Natural language question to ask the knowledge base.")


class IngestRequest(BaseModel):
    """Payload to trigger document ingestion."""

    path: Optional[str] = Field(
        default=None,
        description="Optional filesystem path to ingest. Defaults to the configured documents directory.",
    )


class QueryResult(BaseModel):
    """Structured response returned by the retrieval pipeline."""

    question: str
    answer: Dict[str, Any]
    completeness: Dict[str, Any]
    sources: List[str]
    context_stats: Dict[str, Any]
    context: Optional[List[Dict[str, Any]]] = None
    context_preview: Optional[str] = None
    retrieval_strategy: Optional[str] = None
    follow_up: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional follow-up question payload when clarification is recommended.",
    )


class IngestResponse(BaseModel):
    """Response returned after documents are ingested."""

    nodes_ingested: int
    documents_directory: str


class UploadResponse(BaseModel):
    """Information about uploaded documents and optional ingestion."""

    uploaded: List[str]
    auto_ingest: bool = False
    nodes_ingested: Optional[int] = None


class DocumentInfo(BaseModel):
    """Metadata about a stored document."""

    path: str
    size_bytes: int


class DocumentListResponse(BaseModel):
    """Listing of available documents in the knowledge base."""

    documents: List[DocumentInfo]


class HealthResponse(BaseModel):
    """Simple health-check response."""

    status: str = "ok"
    ollama_base_url: str
