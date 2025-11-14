"""Pydantic models shared across the application layers."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single conversational message exchanged with the assistant."""

    role: Literal["user", "assistant", "system"] = Field(
        ..., description="Speaker role following the OpenAI chat message schema.",
    )
    content: str = Field(..., min_length=1, description="Message contents in plain text.")


class QueryRequest(BaseModel):
    """Incoming payload for question answering."""

    question: str = Field(..., min_length=3, description="Natural language question to ask the knowledge base.")
    history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Optional list of prior conversation turns to preserve context across follow-ups.",
    )


class IngestRequest(BaseModel):
    """Payload to trigger document ingestion."""

    path: Optional[str] = Field(
        default=None,
        description="Optional filesystem path to ingest. Defaults to the configured documents directory.",
    )


class QueryResult(BaseModel):
    """Structured response returned by the retrieval pipeline."""

    question: str
    standalone_question: Optional[str] = Field(
        default=None,
        description="Standalone question interpreted from the conversation, if different from the original input.",
    )
    answer: Dict[str, Any]
    completeness: Dict[str, Any]
    sources: List[str]
    context_stats: Dict[str, Any]
    context: Optional[List[Dict[str, Any]]] = None
    context_preview: Optional[str] = None
    context_text: Optional[str] = None
    history_text: Optional[str] = None
    retrieval_strategy: Optional[str] = None
    rewrite: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Metadata about question rewriting, including whether a rewrite occurred and justification.",
    )
    follow_up: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional follow-up question payload when clarification is recommended.",
    )
    derivation_requested: Optional[bool] = Field(
        default=None,
        description="Indicates whether the pipeline treated the turn as a derivation/calculation request.",
    )
    research_mode: Optional[bool] = Field(
        default=None,
        description="Signals that the pipeline enabled research mode for agent-style synthesis.",
    )
    research_plan: Optional[Dict[str, List[str]]] = Field(
        default=None,
        description="Structured research planner notes used to guide the final answer when research mode is active.",
    )
    auto_enrichment: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Metadata describing any automatic enrichment performed during the turn.",
    )
    feedback_hint: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Summary of how prior user feedback influenced this answer.",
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


class FeedbackRequest(BaseModel):
    """User-submitted rating for an answer."""

    question: str = Field(..., min_length=3)
    answer: str = Field(..., min_length=1)
    rating: Literal["up", "down"]
    notes: Optional[str] = Field(default=None, description="Optional free-form feedback comment.")
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional metadata (e.g. auto-enrichment info) captured alongside the rating.",
    )


class FeedbackResponse(BaseModel):
    """Acknowledgement payload returned after storing feedback."""

    status: str
    record: Dict[str, Any]
    file: str
