# Retrieval-Augmented QA Demo

This project provides a LangChain-based retrieval-augmented question answering (RAG) pipeline tailored to **Challenge 2** from `challange.md`. It supports ingesting local documents into a persistent Chroma vector store, querying them with a local Ollama model by default, and receiving structured answers with completeness assessments and enrichment suggestions.

## Features

1. **Persistent vector store** powered by Chroma with Ollama-based embeddings (FastEmbed and Hugging Face fallbacks remain available).
2. **Local-first LLM backend** configured for Ollama by default (OpenAI can be enabled via configuration).
3. **Document ingestion pipeline** with progress reporting, batch uploads, and graceful error handling for embedding failures.
4. **Structured retrieval chain** that prompts the LLM to return JSON `{answer, confidence, missing_info}` and a separate completeness assessment.
5. **Fallback-aware retrieval** that automatically downgrades to alternative strategies when similarity search yields no results.
6. **CLI interface** (`python -m app.cli`) that streams ingestion progress, surfaces retrieval strategies, and prints structured answers.

## Setup

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure the language model backend.

   The application now defaults to Ollama and expects the embedding (`nomic-embed-text`) and chat (`qwen2:1.5b`) models to be pulled locally. Ensure `ollama serve` is running and run `ollama pull nomic-embed-text` plus your chosen chat model before starting.

   ```bash
   # Ollama (default)
   export APP_LLM_BACKEND="ollama"
   export APP_MODEL="qwen2:1.5b"           # override to match a locally installed chat model
   export APP_EMBEDDING_MODEL="nomic-embed-text"  # override if you prefer a different embedding model
   export APP_OLLAMA_BASE_URL="http://localhost:11434"  # adjust when Ollama runs remotely
   ```

   To use OpenAI instead, set `APP_LLM_BACKEND=openai` and provide `OPENAI_API_KEY`. Additional embedding backends (FastEmbed, Hugging Face local, Hugging Face Hub) can be selected with `APP_EMBEDDING_BACKEND`. See `src/app/config.py` for all tunable settings.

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
   - Retrieval strategy (e.g. relevance scoring, plain similarity, collection snapshot)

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
