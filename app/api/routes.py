import uuid
import tempfile
import logging
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException

from app.auth.auth import verify_api_key
from app.config import get_settings
from app.ingestion.parser import parse_file, UnsupportedFileType
from app.ingestion.chunker import chunk_text
from app.embeddings.embedding_service import get_embedding_service
from app.vectorstore.qdrant_store import get_vector_store
from app.agent.research_agent import ResearchAgent
from app.models.schemas import IngestResponse, QueryRequest, QueryResponse

logger = logging.getLogger("research_agent")
router = APIRouter()

_agent: ResearchAgent | None = None


def get_agent() -> ResearchAgent:
    global _agent
    if _agent is None:
        _agent = ResearchAgent()
    return _agent


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/ingest", response_model=IngestResponse, dependencies=[Depends(verify_api_key)])
async def ingest_document(file: UploadFile = File(...)):
    settings = get_settings()
    suffix = Path(file.filename).suffix.lower()

    if suffix not in (".pdf", ".docx", ".txt", ".md"):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        text = parse_file(tmp_path)
    except UnsupportedFileType as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if not text.strip():
        raise HTTPException(status_code=422, detail="No extractable text found in document")

    chunks = chunk_text(
        text,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    embedder = get_embedding_service()
    vectors = embedder.embed(chunks)

    document_id = str(uuid.uuid4())
    store = get_vector_store()
    count = store.upsert_chunks(document_id, file.filename, chunks, vectors)

    logger.info(f"Ingested {file.filename}: {count} chunks indexed")
    return IngestResponse(document_id=document_id, filename=file.filename, chunks_indexed=count)


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
def query(request: QueryRequest, agent: ResearchAgent = Depends(get_agent)):
    return agent.answer(request.query, top_k=request.top_k)
