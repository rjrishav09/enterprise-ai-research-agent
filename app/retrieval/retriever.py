"""
Retrieval layer.

Converts a user query into a semantic search over Qdrant, applies a
relevance threshold (Q44 — grounded responses instead of assumptions),
and returns ranked, scored chunks with their source metadata.
"""
from dataclasses import dataclass
from app.config import get_settings
from app.embeddings.embedding_service import get_embedding_service
from app.vectorstore.qdrant_store import get_vector_store


@dataclass
class RetrievedChunk:
    document_id: str
    filename: str
    chunk_id: str
    text: str
    score: float


class Retriever:
    def __init__(self):
        self.settings = get_settings()
        self.embedder = get_embedding_service()
        self.store = get_vector_store()

    def retrieve(
        self, query: str, top_k: int | None = None, metadata_filter: dict | None = None
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.settings.top_k
        query_vector = self.embedder.embed_one(query)
        raw_results = self.store.search(query_vector, top_k=top_k, metadata_filter=metadata_filter)

        results = []
        for r in raw_results:
            if r.score < self.settings.relevance_threshold:
                continue  # below threshold -> not confidently relevant, drop it
            results.append(
                RetrievedChunk(
                    document_id=r.payload["document_id"],
                    filename=r.payload["filename"],
                    chunk_id=r.payload["chunk_id"],
                    text=r.payload["text"],
                    score=r.score,
                )
            )
        return results
