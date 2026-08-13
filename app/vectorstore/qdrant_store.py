"""
Vector store layer (Qdrant).

Why Qdrant: open-source, fast HNSW-based ANN search, native metadata
filtering (needed for access control / source-reliability filtering in
Q51), and it can run embedded (no separate server) for local dev while
using the identical client API against a hosted cluster in production —
so moving from 100 to 100,000 documents (Q43) is a config change, not a
rewrite.
"""
import uuid
from functools import lru_cache
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from app.config import get_settings


class QdrantStore:
    def __init__(self):
        settings = get_settings()
        self.collection = settings.qdrant_collection
        self.client = QdrantClient(path=settings.qdrant_path)
        self._ensure_collection(settings.embedding_dim)

    def _ensure_collection(self, dim: int):
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection not in existing:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def upsert_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: list[str],
        vectors: list[list[float]],
        extra_metadata: dict | None = None,
    ) -> int:
        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            chunk_id = f"{document_id}-{i}"
            payload = {
                "document_id": document_id,
                "filename": filename,
                "chunk_id": chunk_id,
                "text": chunk,
                **(extra_metadata or {}),
            }
            points.append(
                PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload)
            )
        self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict | None = None,
    ):
        qfilter = None
        if metadata_filter:
            qfilter = Filter(
                must=[
                    FieldCondition(key=k, match=MatchValue(value=v))
                    for k, v in metadata_filter.items()
                ]
            )
        # Newer qdrant-client versions (1.12+) replaced the old .search()
        # method with .query_points(), which wraps results in a
        # QueryResponse object (.points) instead of returning a bare list.
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k,
            query_filter=qfilter,
        )
        return response.points


@lru_cache
def get_vector_store() -> QdrantStore:
    return QdrantStore()