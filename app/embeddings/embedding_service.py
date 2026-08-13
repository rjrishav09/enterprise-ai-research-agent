"""
Embedding layer — turns text into vectors for semantic search.

Wrapped behind a class (not called inline everywhere) so the model can be
swapped later (e.g. an enterprise-hosted embedding model) without touching
ingestion or retrieval code — the "model abstraction" pattern from Q71.
"""
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from app.config import get_settings


class EmbeddingService:
    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self._model = SentenceTransformer(self.model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
