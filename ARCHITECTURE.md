# Enterprise AI Research Agent

### System Architecture & Technical Specifications

A production-oriented **Retrieval-Augmented Generation (RAG)** system for enterprise document intelligence. The architecture is a **Modular Monolith** with clearly isolated ingestion, retrieval, agent, LLM, and validation layers.

> **Note on scope:** this document distinguishes what is **built and running** in this submission from what is **designed for, but not yet implemented** — flagged inline. That distinction is deliberate: the goal was to prove the core RAG loop end-to-end within the build window, with clear extension points for the rest.

## Architecture Overview

```mermaid
graph TD
    Client[Client / Frontend]
    API[FastAPI Gateway]
    Auth[API Key Auth]
    Parser[Document Parser]
    Chunker[Token Chunker]
    Embed[Embedding Service]
    Agent[Research Agent]
    Retriever[Retriever]
    LLM[LLM Service]
    Validator[Grounding Validator]
    Qdrant[(Qdrant)]
    PG[(PostgreSQL — planned)]
    S3[(Object Storage — planned)]

    Client -->|HTTPS| API
    API --> Auth
    Auth -->|/ingest| Parser
    Auth -->|/query| Agent

    Parser --> Chunker
    Chunker --> Embed
    Embed -->|Vectors + Metadata| Qdrant
    Parser -.->|Original Files, not yet wired| S3
    Parser -.->|Metadata / Audit, not yet wired| PG

    Agent --> Retriever
    Retriever -->|Semantic Search| Qdrant
    Retriever -->|Ranked Chunks| Agent
    Agent -->|Context + Query| LLM
    LLM --> Validator
    Validator -->|Verified Answer + Citations| API
```

**Built and running:** Client → API → Auth → Parser → Chunker → Embed → Qdrant → Agent → Retriever → LLM → Validator → response.
**Designed but not wired in this build:** PostgreSQL (metadata/audit/ACLs) and object storage (original files) — dotted in the diagram. Qdrant currently stores chunk text directly in its payload, which is sufficient for the demo scale but would move to object storage + PostgreSQL metadata at production scale (see Scaling Strategy).

## Query Lifecycle

```text
User Query
    ↓
FastAPI Gateway
    ↓
API Key Authentication
    ↓
Research Agent
    ↓
Query Embedding
    ↓
Qdrant Semantic Search (thresholded)
    ↓
Top-K Relevant Chunks
    ↓
Context + Query → LLM
    ↓
Grounding Validation
    ↓
Answer + Sources + Metadata
```

The retrieval process performs semantic search using a configurable relevance threshold (`RELEVANCE_THRESHOLD`), builds a context-only prompt from the surviving chunks, generates a response through the LLM abstraction layer, and validates the result for grounding before returning it.

## Core Components

| Component             | Responsibility                                           | Status |
|------------------------|------------------------------------------------------------|--------|
| **Parser**             | Extract text from PDF, DOCX, TXT, and Markdown             | ✅ Implemented |
| **Chunker**             | Token-bounded, overlapping chunks                          | ✅ Implemented |
| **Embedding Service**   | Converts documents and queries into vectors (local, no API key) | ✅ Implemented |
| **Qdrant Store**        | Vector indexing, persistence, and ANN search                | ✅ Implemented |
| **Retriever**           | Ranking, filtering, relevance thresholding                  | ✅ Implemented |
| **Research Agent**      | Orchestrates retrieval, prompting, and synthesis            | ✅ Implemented |
| **LLM Service**         | Provider-independent interface (Mock / Groq / Anthropic)    | ✅ Implemented |
| **Validator**           | Checks grounding and source density                         | ✅ Implemented |
| **Auth Layer**          | Shared API-key check on protected routes                    | ✅ Implemented (simple) |
| **RBAC / multi-tenancy**| Per-tenant roles and access control                          | 🔜 Designed, not yet implemented |
| **Rate limiting**       | Per-key or per-tenant request throttling                     | 🔜 Designed, not yet implemented |

Each subsystem sits behind a narrow interface, so the embedding model, vector database, or LLM provider can be swapped without touching the orchestration logic in `research_agent.py`.

## Data Architecture

### Persistent today

```text
Qdrant
→ Chunk text + embeddings + retrieval metadata (document_id, filename, chunk_id)
```

### Persistent — planned for production scale

```text
Object Storage
→ Original enterprise documents

PostgreSQL
→ Document metadata, ACLs, audit logs, usage metrics
```

### Ephemeral runtime data (today)

```text
Query retrieval → ranked context chunks
Prompt assembly → the constructed system + user prompt
LLM pipeline    → raw model output before validation
```

Persistent and runtime data are kept separate by design, so enterprise source data stays durable while query-specific context is discarded after each request — this separation is already true of the current implementation, not just the planned one.

## Scaling Strategy (proposed — not required for this demo's scale)

The core loop (parse → chunk → embed → index → retrieve → generate → validate) does not change from 100 to 100,000 documents; only the infrastructure around it does:

- **Async ingestion** via Celery/Redis workers instead of synchronous request handling
- **Batch embeddings** across CPU/GPU worker pools
- **Distributed Qdrant** with HNSW tuning and metadata payload indexes
- **Stateless FastAPI** instances behind a load balancer (already stateless today, so this is a deployment change, not a code change)
- **Redis caching** for repeated or near-duplicate queries

## Fault Tolerance

```text
LLM Request
    ↓
Provider (Groq / Anthropic)
    │
    ├── Success → Validation → Response
    │
    └── Failure → Tenacity retry, exponential backoff (3 attempts)
          │
          └── All retries exhausted → request fails today
                (secondary-provider failover and a "citations-only,
                 no-summary" degraded mode are designed extensions,
                 not yet implemented — see llm_service.py)
```

Retries with exponential backoff (via `tenacity`) are implemented today on both the Groq and Anthropic providers. Automatic failover to a secondary provider, and a degraded mode that returns retrieved citations without an LLM-generated summary, are the next planned additions — the provider abstraction in `llm_service.py` is already structured to support both without touching the agent or API layer.

## Architectural Decision: Modular Monolith → Microservices-Ready

The project deliberately uses a **Modular Monolith** rather than distributed microservices for this build.

**Why:**
- Lower operational complexity for a 2-day build window
- No inter-service networking to debug during development
- Easier local testing and live demo
- Clear internal module boundaries (already enforced by the folder structure)
- A straightforward migration path: ingestion, retrieval, and the LLM service are each already isolated behind their own module and could be extracted behind dedicated API contracts later, without rewriting the core application

### Design Principles

**Modular • Grounded • Provider-Agnostic • Testable • Honest about current scope**