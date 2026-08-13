# Enterprise AI Research Agent

A modular **Retrieval-Augmented Generation (RAG)** system built for the **MODUS Enterprise AI Build Challenge**. It lets an enterprise query its own documents and get **grounded, source-cited answers** — no unsupported claims, every response traceable back to the passage that produced it.

## Overview

The Enterprise AI Research Agent turns unstructured enterprise documents into a searchable, queryable knowledge base.

It combines **document ingestion, semantic embeddings, Qdrant vector search, LLM reasoning, and deterministic validation** so that answers come from retrieved enterprise context rather than the model's unsupported prior knowledge.

### Key Features

- **Semantic Search** — retrieves the most relevant document chunks for a query
- **Source Grounding** — answers are generated only from retrieved context
- **Citation Enforcement** — every response includes the exact chunks and relevance scores that support it
- **Validation Layer** — deterministically flags low-confidence or ungrounded responses before they reach the user
- **LLM Abstraction** — swap between Mock, Groq, and Anthropic with a single config change
- **Offline-First** — local embeddings, embedded Qdrant, and a mock LLM mean the full pipeline runs with zero external dependencies during development
- **FastAPI backend** — REST API with automatic Swagger/OpenAPI docs
- **Modular architecture** — each layer (ingestion, retrieval, LLM, validation) is independently swappable and could be extracted into its own service later

---

## Architecture

```text
                    INGESTION PHASE

 Enterprise Documents
         │
         ▼
   Document Parser        (pdf / docx / txt / md)
         │
         ▼
   Chunker                (token-bounded, overlapping)
         │
         ▼
   Sentence Transformers  (local embeddings)
         │
         ▼
   Qdrant Vector DB


                    QUERY PHASE

 User Query ──► FastAPI ──► API Key Auth
                                │
                                ▼
                        Research Agent
                                │
                                ▼
                      Semantic Retrieval
                                │
                                ▼
                        Qdrant Search
                                │
                                ▼
                   Relevant Chunks + Scores
                                │
                                ▼
                          LLM Service
                     (Mock / Groq / Anthropic)
                                │
                                ▼
                    Grounding Validator
                                │
                                ▼
                  Answer + Source Citations
```

---

## Technology Stack

| Component  | Technology                  | Purpose                             |
|------------|------------------------------|--------------------------------------|
| API        | FastAPI                     | REST API & auto-generated OpenAPI docs |
| Embeddings | Sentence Transformers       | Local semantic embeddings (no API key needed) |
| Vector DB  | Qdrant (embedded mode)      | Similarity / ANN search, no separate server |
| Agent      | Custom Research Agent       | Retrieval + reasoning orchestration |
| LLM        | Mock / Groq / Anthropic     | Answer generation, provider-abstracted |
| Validation | Deterministic Validator     | Post-hoc grounding checks |
| Testing    | Pytest                      | Unit & integration tests |
| Frontend   | HTML / CSS / vanilla JS     | Demo UI served by FastAPI |

### LLM Providers

```text
mock       → offline development, CI, zero external dependencies
groq       → fast, free-tier live demo (Llama 3.3)
anthropic  → alternative provider for production-grade reasoning
```

---

## Project Structure

```text
enterprise-ai-research-agent/
├── app/
│   ├── api/            routes.py — FastAPI endpoints
│   ├── auth/           auth.py — API key verification
│   ├── agent/          research_agent.py — orchestrates retrieval + LLM + validation
│   ├── ingestion/       parser.py, chunker.py
│   ├── embeddings/     embedding_service.py
│   ├── vectorstore/    qdrant_store.py
│   ├── retrieval/      retriever.py
│   ├── llm/            llm_service.py — Mock / Groq / Anthropic abstraction
│   ├── validation/     validator.py — grounding checks
│   ├── models/         schemas.py — Pydantic request/response models
│   ├── config.py       centralized settings
│   └── main.py         app entry point
├── frontend/            demo UI (index.html)
├── data/sample_docs/    sample enterprise documents
├── tests/               test_basic.py
├── Dockerfile
├── .env.example
├── requirements.txt
└── ARCHITECTURE.md      full design rationale + diagrams
```

---

## Quick Start

### 1. Install

```bash
cd enterprise-ai-research-agent

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

For fully offline development:
```env
LLM_PROVIDER=mock
```

For a live demo:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key_here
```

### 3. Run

```bash
uvicorn app.main:app --reload
```

- Demo UI: `http://localhost:8000`
- Swagger API docs: `http://localhost:8000/docs`

---

## REST API

### Ingest a document

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "x-api-key: dev-local-key" \
  -F "file=@data/sample_docs/deployment_policy.txt"
```

Response:
```json
{
  "document_id": "b28d6117-a129-4108-a7f7-5e7e766eaee4",
  "filename": "deployment_policy.txt",
  "chunks_indexed": 4
}
```

### Query the agent

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "x-api-key: dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the rollback requirement?"}'
```

Response:
```json
{
  "query": "What is the rollback requirement?",
  "answer": "Rollbacks must be possible within five minutes of a failed deployment being detected.",
  "grounded": true,
  "sources": [
    {
      "document_id": "b28d6117-a129-4108-a7f7-5e7e766eaee4",
      "filename": "deployment_policy.txt",
      "chunk_id": "b28d6117-a129-4108-a7f7-5e7e766eaee4-1",
      "score": 0.72,
      "snippet": "Rollbacks must be possible within five minutes..."
    }
  ],
  "reasoning_summary": "Retrieved 1 chunk(s) above the relevance threshold from 1 document(s); generated a grounded answer constrained to that context.",
  "warnings": []
}
```

---

## Testing

```bash
pytest -v
```

Covers:
- Token-based chunking with overlap
- Document parsing (txt/pdf/docx) and rejection of unsupported file types
- Mock LLM's uncertainty behavior when no context is retrieved
- Groq provider's fail-fast behavior when no API key is configured
- Validator flagging responses with no supporting sources
- Full end-to-end ingest → embed → retrieve → generate → validate pipeline

---

## Why This Architecture?

The system is deliberately built as a **modular monolith**: simple enough to run and demo locally within a 2-day build window, while keeping clear internal boundaries so any layer can be extracted into its own service later without a rewrite.

```text
Local demo
    ↓
Modular monolith (this build)
    ↓
Containerized deployment
    ↓
Independently scaled services (ingestion, retrieval, LLM)
    ↓
Enterprise cloud infrastructure
```

This balances simplicity, development speed, and a credible path to production scale — see `ARCHITECTURE.md` for the full rationale behind each decision.

---

## Core Pipeline

```text
Documents → Parse → Chunk → Embed → Qdrant → Retrieve
→ Research Agent → LLM → Validate → Grounded Answer + Citations
```

**Enterprise AI Research Agent** — turning proprietary enterprise knowledge into reliable, source-traceable intelligence.