"""
Central configuration for the Enterprise AI Research Agent.

Design decision: all environment-dependent values live here so that
swapping models / vector stores / thresholds never requires touching
business logic elsewhere in the app (see Q42 / Q71 in the design notes:
"add functionality without redesigning the entire system").
"""
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # --- App ---
    app_name: str = "Enterprise AI Research Agent"
    api_key: str = "dev-local-key"  # simple shared-secret auth for the demo

    # --- Embeddings ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # --- Vector store (Qdrant) ---
    qdrant_path: str = "./qdrant_storage"   # embedded/local mode, no server needed
    qdrant_collection: str = "enterprise_knowledge"

    # --- Chunking ---
    chunk_size_tokens: int = 300
    chunk_overlap_tokens: int = 50

    # --- Retrieval ---
    top_k: int = 5
    relevance_threshold: float = 0.25  # cosine similarity floor

    # --- LLM ---
    llm_provider: str = "mock"   # "groq" | "anthropic" | "mock"  (model abstraction layer)
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-4-6"
    max_tokens: int = 800

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache
def get_settings() -> Settings:
    return Settings()
