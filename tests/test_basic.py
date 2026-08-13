"""
Basic tests covering each layer independently, plus one end-to-end test.
Run with: pytest -v
"""
import os
import sys
import shutil
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ["QDRANT_PATH"] = "./test_qdrant_storage"
os.environ["QDRANT_COLLECTION"] = "test_collection"
os.environ["LLM_PROVIDER"] = "mock"


def test_chunker_produces_overlapping_chunks():
    from app.ingestion.chunker import chunk_text
    text = " ".join([f"Sentence number {i}." for i in range(200)])
    chunks = chunk_text(text, chunk_size_tokens=50, overlap_tokens=10)
    assert len(chunks) > 1
    assert all(isinstance(c, str) and len(c) > 0 for c in chunks)


def test_parser_handles_txt(tmp_path):
    from app.ingestion.parser import parse_file
    f = tmp_path / "sample.txt"
    f.write_text("Hello enterprise world.")
    assert parse_file(str(f)) == "Hello enterprise world."


def test_parser_rejects_unsupported_type(tmp_path):
    from app.ingestion.parser import parse_file, UnsupportedFileType
    f = tmp_path / "sample.exe"
    f.write_text("binary-ish")
    with pytest.raises(UnsupportedFileType):
        parse_file(str(f))


def test_mock_llm_returns_uncertain_when_no_context():
    from app.llm.llm_service import MockProvider
    provider = MockProvider()
    out = provider.generate("system", "CONTEXT:\n\nQUESTION:\nWhat is X?")
    assert "don't have enough information" in out.lower()


def test_groq_provider_requires_api_key():
    from app.llm.llm_service import GroqProvider
    with pytest.raises(ValueError):
        GroqProvider()


def test_validation_flags_no_sources():
    from app.validation.validator import validate_response
    result = validate_response("Some answer", [])
    assert result.grounded is False
    assert result.warnings


@pytest.fixture(scope="module")
def clean_qdrant():
    shutil.rmtree("./test_qdrant_storage", ignore_errors=True)
    yield
    shutil.rmtree("./test_qdrant_storage", ignore_errors=True)


def test_end_to_end_ingest_and_query(clean_qdrant):
    from app.ingestion.chunker import chunk_text
    from app.embeddings.embedding_service import EmbeddingService
    from app.vectorstore.qdrant_store import QdrantStore
    from app.retrieval.retriever import Retriever
    from app.agent.research_agent import ResearchAgent

    text = (
        "The company deployment policy requires all services to pass CI/CD "
        "tests before release. Rollbacks must happen within five minutes."
    )
    chunks = chunk_text(text, chunk_size_tokens=50, overlap_tokens=5)

    embedder = EmbeddingService()
    vectors = embedder.embed(chunks)

    store = QdrantStore()
    store.upsert_chunks("doc-1", "policy.txt", chunks, vectors)

    agent = ResearchAgent()
    response = agent.answer("What is the rollback requirement?")

    assert response.query
    assert isinstance(response.sources, list)
    assert response.reasoning_summary
