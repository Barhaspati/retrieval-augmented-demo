# Retrieval-Augmented QA Demo

This project now uses **LlamaIndex** end-to-end for the retrieval-augmented question answering (RAG) workflow described in **Challenge 2** from `challange.md`. Documents are chunked and embedded with Ollama locally, persisted as a LlamaIndex vector store, and queried through the same Ollama runtime to produce structured answers and completeness checks.

## Features

1. **Persistent LlamaIndex storage** that saves embeddings and index metadata under `storage/` for fast reloads.
2. **Full Ollama stack**: both embeddings and chat completions run against locally hosted Ollama models (no LangChain dependency).
3. **Straightforward ingestion workflow** driven by LlamaIndex readers and node parsers with status callbacks for CLI feedback.
4. **Structured answer synthesis** that keeps the JSON `{answer, confidence, missing_info}` contract plus a completeness assessment prompt.
5. **LlamaIndex-powered retrieval** with metadata-rich source reporting for transparency during debugging or demos.
6. **CLI interface** (`python -m app.cli`) that echoes ingestion progress and prints structured answers with retrieved sources and stats.

## Setup

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Pull the required Ollama models and ensure the daemon is running.

   ```bash
   ollama pull nomic-embed-text   # embedding model used during ingestion
   ollama pull qwen2:1.5b         # default chat model for answering questions
   ollama serve                   # start the Ollama HTTP service
   ```

   Override the defaults with `APP_EMBEDDING_MODEL` or `APP_MODEL` if you prefer different Ollama models. The service URL and timeouts can be adjusted through the environment variables in `src/app/config.py`.

## Usage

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
   - Completeness assessment with gaps and enrichment suggestions
   - Context statistics (document count, similarity scores, character totals)
   - Retrieval strategy (`llamaindex_vector_search`)

## Project Structure

```
src/
  app/
    cli.py            # CLI entrypoint
    config.py         # Paths and tunable settings
    embeddings.py     # LlamaIndex Ollama embedding factory
    ingest.py         # LlamaIndex document loading + chunking pipeline
    llm.py            # Ollama-backed LLM helpers + shared prompts
    retrieval.py      # LlamaIndex retrieval + structured answer/completeness chain
requirements.txt
README.md
```

Vector store data persists under `storage/` by default; remove that folder to reset the knowledge base.
