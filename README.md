# Retrieval-Augmented QA Demo

This project provides a minimal LangChain-based retrieval-augmented question answering (RAG) pipeline. It supports ingesting local documents into a persistent Chroma vector store, querying them with an LLM, and receiving structured answers with completeness assessments and enrichment suggestions.

## Features

1. **LangChain scaffold** using a persistent in-process Chroma vector store with sentence-transformer embeddings.
2. **Flexible LLM backend** supporting OpenAI APIs or local Ollama chat models.
3. **Document ingestion pipeline** that loads, chunks, embeds, and stores supported text and markdown files.
4. **Structured retrieval chain** that prompts the LLM to return JSON `{answer, confidence, missing_info}`.
5. **Completeness check** that evaluates retrieval statistics and requests enrichment suggestions from the LLM.
6. **CLI interface** (`python -m app.cli`) that shows the query, retrieved sources, structured answer, completeness report, and context statistics.

## Setup

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Provide an OpenAI API key (default backend) or configure Ollama:

   ```bash
   # OpenAI (default)
   export OPENAI_API_KEY="sk-..."

   # --- or ---

   # Ollama (requires local Ollama runtime and model pull)
   export APP_LLM_BACKEND="ollama"
   export APP_MODEL="llama2"
   # Optional if your Ollama server is remote
   export APP_OLLAMA_BASE_URL="http://localhost:11434"
   ```

   You can optionally customise configuration via environment variables (see `src/app/config.py`).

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

## Project Structure

```
src/
  app/
    cli.py            # CLI entrypoint
    config.py         # Paths and tunable settings
    embeddings.py     # Embedding factory (sentence-transformers)
    ingest.py         # Document loading + chunking pipeline
    llm.py            # Helper for LLM invocations
    retrieval.py      # Retrieval + answer + completeness chain
requirements.txt
README.md
```

Vector store data persists under `storage/` by default; remove that folder to reset the knowledge base.
