# Graph RAG Cheat Sheet

Graph Retrieval-Augmented Generation (Graph RAG) pairs a knowledge graph with traditional document retrieval so the model can ground answers in both structured relationships and long-form passages.

## Core Ideas
- Build or import a graph that encodes entities and relationships discovered during ingestion.
- Store the same source documents in a vector index for passage-level recall.
- At query time, pull subgraphs that connect relevant entities **and** retrieve supporting passages; feed both into the LLM.

## Building a Graph RAG Pipeline
1. **Ingest content** – chunk documents, embed the chunks, and persist them in a vector store.
2. **Extract relationships** – run an information extraction pass (e.g., via LlamaIndex's knowledge graph builder) to emit subject–relation–object triplets.
3. **Persist the graph** – store triplets in a graph database or an embedded index for quick neighbourhood lookups.
4. **Retrieve context** – when a question arrives, retrieve top-k passages and fetch the most relevant subgraph around the entities mentioned in the question.
5. **Synthesize the answer** – prompt the LLM with both the passages and the graph evidence so it can explain how facts connect.
6. **Check completeness** – evaluate whether the answer fully addresses the question and note any missing details or suggested follow-up sources.

## Why Use It?
- Graph context helps the LLM follow multi-hop relationships and avoid dropping key connections.
- The combination of graph structure and unstructured passages reduces hallucination risk because each claim must be supported by either a triplet or a quoted passage.
- Feedback on answers can be fed back into retrieval heuristics (e.g., raise `top_k` for poorly rated topics) to continuously improve.

