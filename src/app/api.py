"""FastAPI application exposing the full knowledge base lifecycle."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from . import config
from .feedback import record_feedback
from .ingest import ingest_documents
from .models import (
    DocumentInfo,
    DocumentListResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResult,
    UploadResponse,
)
from .retrieval import retrieve_and_answer


templates = Jinja2Templates(directory=str(config.BASE_DIR / "templates"))

app = FastAPI(title="Wand AI Knowledge Base", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Serve the interactive console UI."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return a lightweight health check payload."""
    return HealthResponse(ollama_base_url=config.OLLAMA_BASE_URL)


@app.get("/api/documents", response_model=DocumentListResponse)
async def list_documents() -> DocumentListResponse:
    """List stored documents that are available for ingestion/search."""
    documents: List[DocumentInfo] = []
    if config.DOCUMENTS_DIR.exists():
        for file_path in sorted(config.DOCUMENTS_DIR.glob("**/*")):
            if not file_path.is_file():
                continue
            try:
                display_path = str(file_path.relative_to(config.BASE_DIR))
            except ValueError:
                display_path = str(file_path)
            documents.append(DocumentInfo(path=display_path, size_bytes=file_path.stat().st_size))
    return DocumentListResponse(documents=documents)


@app.post("/api/upload", response_model=UploadResponse)
async def upload_documents(
    files: List[UploadFile] = File(...),
    auto_ingest: bool = Form(False),
) -> UploadResponse:
    """Store uploaded files in the documents directory and optionally ingest them."""
    saved_files: List[str] = []
    for upload in files:
        filename = Path(upload.filename or "").name
        if not filename:
            continue
        destination = config.DOCUMENTS_DIR / filename
        with destination.open("wb") as handle:
            contents = await upload.read()
            handle.write(contents)
        await upload.close()
        try:
            display_path = str(destination.relative_to(config.BASE_DIR))
        except ValueError:
            display_path = str(destination)
        saved_files.append(display_path)

    nodes_ingested = None
    if auto_ingest and saved_files:
        nodes_ingested = await run_in_threadpool(ingest_documents, None)

    return UploadResponse(uploaded=saved_files, auto_ingest=auto_ingest, nodes_ingested=nodes_ingested)


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_endpoint(request: IngestRequest) -> IngestResponse:
    """Trigger ingestion for either the supplied path or the default documents directory."""
    try:
        nodes = await run_in_threadpool(ingest_documents, request.path)
    except FileNotFoundError as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return IngestResponse(nodes_ingested=nodes, documents_directory=str(config.DOCUMENTS_DIR))


@app.post("/api/query", response_model=QueryResult)
async def query_endpoint(payload: QueryRequest) -> QueryResult:
    """Run a knowledge base query and return the structured response."""
    try:
        result_dict = await run_in_threadpool(
            retrieve_and_answer,
            payload.question,
            payload.history,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return QueryResult(**result_dict)


@app.post("/api/feedback", response_model=FeedbackResponse)
async def feedback_endpoint(payload: FeedbackRequest) -> FeedbackResponse:
    """Record a thumbs-up or thumbs-down rating for an answer."""

    try:
        result = await run_in_threadpool(
            record_feedback,
            question=payload.question,
            answer=payload.answer,
            rating=payload.rating,
            notes=payload.notes,
            metadata=payload.metadata,
        )
    except Exception as exc:  # pragma: no cover - defensive persistence
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return FeedbackResponse(**result)


@app.post("/api/query/stream")
async def query_stream_endpoint(payload: QueryRequest) -> StreamingResponse:
    """Stream progress updates and the final answer for a knowledge base query."""

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

    def emit(event: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, dict(event))

    async def run_pipeline() -> None:
        try:
            result = await loop.run_in_executor(
                None,
                lambda: retrieve_and_answer(payload.question, payload.history, emit),
            )
            await queue.put({"type": "final", "message": "Response ready.", "result": result})
        except RuntimeError as exc:
            await queue.put(
                {
                    "type": "error",
                    "message": str(exc),
                    "status": 400,
                }
            )
        except Exception as exc:  # pragma: no cover - defensive
            await queue.put(
                {
                    "type": "error",
                    "message": str(exc),
                    "status": 500,
                }
            )
        finally:
            await queue.put({"type": "end"})

    asyncio.create_task(run_pipeline())

    async def event_stream():  # type: ignore[no-untyped-def]
        try:
            while True:
                event = await queue.get()
                if event.get("type") == "end":
                    break
                yield (json.dumps(event) + "\n").encode("utf-8")
        finally:
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:  # pragma: no cover - defensive cleanup
                    break

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
