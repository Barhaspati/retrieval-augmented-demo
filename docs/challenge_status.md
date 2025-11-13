# Challenge 2 Status Overview

This project targets **Challenge 2: AI-Powered Knowledge Base Search & Enrichment** from `challange.md`. The table below summarises what is already implemented and what remains open for future improvement.

| Requirement | Status | Notes |
|-------------|--------|-------|
| Document upload & storage | ✅ Implemented | `python -m app.cli ingest` loads supported files, chunks them with LlamaIndex, and persists the index under `storage/`.
| Natural language search | ✅ Implemented | `python -m app.cli query` performs LlamaIndex vector search against the persisted nodes.
| AI-generated answers | ✅ Implemented | Answers are produced via the Ollama-backed LlamaIndex LLM and returned as structured JSON `{answer, confidence, missing_info}`.
| Completeness detection | ✅ Implemented | A dedicated prompt asks the LLM to rate completeness and highlight missing gaps.
| Enrichment suggestion | ✅ Implemented | The completeness prompt requests `enrichment_sources` to recommend additional data.
| Progress visibility | ✅ Implemented | Ingestion echoes status updates for each stage and the CLI reports the retrieval strategy used.
| Auto-enrichment stretch goal | ⚪️ Not yet | Could be addressed by integrating a trusted web/search connector or calling internal APIs.
| User feedback loop stretch goal | ⚪️ Not yet | A rating mechanism (CLI flag or UI) could be added to capture answer quality and tune prompts.

## Next Steps
- Consider building a lightweight web UI to make document uploads and queries more accessible to non-technical users.
- Implement optional auto-enrichment by querying an external API when the completeness checker reports gaps.
- Add tests for the LlamaIndex ingestion/retrieval wrappers using mocked Ollama responses.
- Expand telemetry or logging around retrieval strategies to support observability in production environments.
