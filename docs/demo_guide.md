# Challenge 2 Demo Guide

This guide summarises the final state of the Challenge 2 project so you can record a walkthrough or present the system quickly.

## Narrative for the Demo Video
1. **Introduce the goal** – "We built a retrieval-augmented knowledge base that uploads documents, answers questions, and grows its context automatically when answers are incomplete."
2. **Show ingestion** – Upload or drop a markdown file via the web UI (or run `python -m app.cli ingest`). Call out the live status messages and the persisted `storage/` folder.
3. **Ask a baseline question** – Use the chat pane to query the newly ingested docs. Point to the streamed events (rewrite, retrieval, answer, completeness) and the structured `{answer, confidence, missing_info}` payload.
4. **Demonstrate completeness + enrichment** – Ask something outside the documents. When the completeness check reports "low", the app hits DuckDuckGo/Wikipedia for a short summary, re-runs the pipeline with that inline snippet, and annotates the final answer with the enrichment metadata.
5. **Show the feedback loop** – Thumb up/down the answer. The event log highlights the stored feedback and the next similar query will bias the retrieval strategy based on historical ratings.
6. **Wrap up** – Mention the trade-offs (local Ollama dependency, limited automated tests) and the next steps listed in `docs/challenge_status.md`.

## Feature Checklist
- Document upload + storage with optional auto-ingest.
- LlamaIndex vector + knowledge graph retrieval.
- Standalone-question rewriting and history filtering to keep context tight.
- Structured answer JSON with grounded citations.
- Completeness judge that lists gaps and suggested enrichment sources.
- Auto-enrichment summaries pulled from trusted public sources (no re-ingestion required).
- Feedback capture API/UI storing events under `data/feedback/events.jsonl`.
- Feedback-aware strategy adjustments with tunable influence.
- Research planner for deep-dive prompts that returns planner notes in the UI.

## Trade-offs from the 24‑Hour Sprint
- **Limited automated testing** – compilation smoke tests only; integration tests around Ollama/LlamaIndex are noted as future work.
- **External lookups kept lightweight** – auto-enrichment fetches short summaries instead of entire pages to avoid slow re-ingestion.
- **Local-first design** – the system assumes a local Ollama runtime; cloud deployment would require swapping in hosted models and secure storage.

## How to Run Locally
1. Install dependencies with `pip install -r requirements.txt`.
2. Start Ollama (`ollama serve`) and pull the default models (`nomic-embed-text`, `gemma3:4b`).
3. Ingest documents via CLI or by uploading through the UI.
4. Launch the FastAPI server: `python -m app.server` and open <http://localhost:8000>.

## Submission Artifacts
- **Codebase** – this repository.
- **Documentation** – `README.md`, `docs/challenge_status.md`, and this guide.
- **Demo video** – record a 3–5 minute Loom using the script above.

