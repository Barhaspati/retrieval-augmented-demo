# Retrieval-Augmented QA Demo

This project now uses **LlamaIndex** end-to-end for the retrieval-augmented question answering (RAG) workflow described in **Challenge 2** from `challange.md`. Documents are chunked and embedded with Ollama locally, persisted as a LlamaIndex vector store, and queried through the same Ollama runtime to produce structured answers and completeness checks.

## Features

1. **Persistent LlamaIndex storage** that saves embeddings and index metadata under `storage/` for fast reloads.
2. **Full Ollama stack**: both embeddings and chat completions run against locally hosted Ollama models (no LangChain dependency).
3. **Context-driven prompting** now feeds the LLM both structured snippets and a human-readable context digest, so the model can quote explicit facts (paths, requirements, numbers) and summarise partial evidence without any challenge-specific hard-coding.
4. **Knowledge graph reasoning** builds and persists a LlamaIndex `KnowledgeGraphIndex` alongside the vector store so the answerer can chain multi-hop facts and expose the supporting triplets to the LLM.
5. **Structured JSON prompting** feeds the LLM a machine-readable payload of snippets to reduce hallucinations and highlight missing context automatically.
6. **Conversational follow-ups** trigger targeted clarifying questions whenever the answer is uncertain, helping users supply missing context for richer results.
7. **Conversation-aware rewriting** normalises elliptical follow-up questions into standalone prompts so retrieval stays grounded even during multi-turn chats.
8. **Multi-channel access**: use the CLI, the FastAPI JSON endpoints, or the bundled browser chat UI for uploads, ingestion, and interactive querying with follow-up recommendations surfaced inline.
9. **Status-rich UX**: CLI commands stream stage-by-stage progress, and the web console now displays real-time retrieval/LLM status updates alongside chat responses, follow-ups, and document inventory.
10. **Configurable generation behaviour** exposes Ollama temperature controls (default `0.6`), letting you tune response creativity without touching the pipeline code.
11. **Noise filtering for knowledge-graph outputs** drops empty graph summaries (e.g. "No.") before they reach the LLM, keeping answers anchored on actual document snippets.
12. **Automatic enrichment retries** watch for low-completeness answers, fetch trusted summaries from the public web using a dedicated user-agent, and feed the snippet straight back into a regenerated answer (no extra ingestion step required).
13. **Built-in feedback loop** captures thumbs-up/down ratings (with optional notes) from the web console and records them under `data/feedback/events.jsonl` for downstream analysis.
14. **Feedback-informed retrieval** analyses stored ratings in real time, scaling its influence with a configurable bias so poorly rated topics automatically expand their retrieval depth or enable research mode.

## Setup

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Pull the required Ollama models and ensure the daemon is running.

   ```bash
   ollama pull nomic-embed-text   # embedding model used during ingestion
   ollama pull gemma3:4b          # default chat model for answering questions
   ollama serve                   # start the Ollama HTTP service
   ```

   Override the defaults with `APP_EMBEDDING_MODEL` or `APP_MODEL` if you prefer different Ollama models (the fallback remains `gemma3:4b`). The service URL and timeouts can be adjusted through the environment variables in `src/app/config.py`.

## Usage

### CLI workflow

1. Place `.txt`, `.md`, `.markdown`, `.rst`, or `.py` files inside the `documents/` folder (or pass a custom path).
2. Ingest the documents:

   ```bash
   python -m app.cli ingest
   ```

3. Ask a question:

   ```bash
   python -m app.cli query "What is this project about?"
   ```

   The CLI prints:

   - The original question
   - Retrieved sources
   - Structured JSON answer `{answer, confidence, missing_info}`
   - Follow-up guidance when more detail from the user would improve the answer
   - Completeness assessment with gaps and enrichment suggestions
   - Context statistics (document count, similarity scores, character totals)
   - Retrieval strategy (e.g. `llamaindex_vector_search + knowledge_graph` when both retrievers contribute)
   - Context excerpts summarising each retrieved node
   - A context digest that mirrors what the LLM sees when producing the answer

### FastAPI web console

Launch the interactive dashboard:

```bash
python -m app.server
```

Visit <http://localhost:8000> to:

- Upload documents (with optional auto-ingestion)
- Trigger ingestion manually for any folder
- Chat with the knowledge base in a multi-turn thread that remembers context, rewrites follow-ups, streams pipeline status updates, and surfaces clarifying suggestions inline
- See when auto-enrichment is triggered, including the external source and inline summary that powered the regenerated answer
- Rate responses with thumbs-up/down controls and optional comments to build a feedback dataset
- Inspect the latest structured response (answer JSON, completeness judgement, follow-up plan) alongside the current document inventory

### JSON & streaming API

All functionality is available programmatically via FastAPI:

- `POST /api/upload` – upload one or more documents (optionally triggering ingestion).
- `POST /api/ingest` – build/update the vector index and knowledge graph from stored documents.
- `POST /api/query` – synchronous question answering that returns a `QueryResult` payload.
- `POST /api/query/stream` – newline-delimited JSON stream that emits pipeline progress events (`status`, `retrieval`, `answer`, etc.) and finishes with the same `QueryResult` payload used elsewhere.
- `POST /api/feedback` – store a thumbs-up/down rating (and optional notes) for a previously returned answer, enabling qualitative review loops.

The streaming endpoint powers the browser chat experience and can be consumed with any HTTP client capable of parsing chunked NDJSON responses.

## Project Structure

```
src/
  app/
    cli.py            # CLI entrypoint
    api.py            # FastAPI application with HTML + JSON routes
    config.py         # Paths and tunable settings
    embeddings.py     # LlamaIndex Ollama embedding factory
    ingest.py         # LlamaIndex document loading + chunking pipeline
    models.py         # Shared Pydantic request/response models
    llm.py            # Ollama-backed LLM helpers + shared prompts
    retrieval.py      # LlamaIndex retrieval + structured answer/completeness chain
    server.py         # Convenience launcher for the FastAPI app
  templates/
    index.html        # Browser UI for upload/ingest/query lifecycle
requirements.txt
README.md
```

Vector store data persists under `storage/` while the knowledge graph lives under `storage/knowledge_graph/`; remove those folders to reset the knowledge base.



## Trade Offs

- Local vs Online : not as performant, however completely secure
- Feedback loop : extra complexity
- external sources : added however, not prompts unoptimized, adds tons of time.

  Overall features are covered from all angles, but the application has became unoptimized and heavy, takes tons of time to pass even 1 query entirely through the pipeline
