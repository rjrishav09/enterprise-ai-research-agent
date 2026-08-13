from pydantic import BaseModel, Field
from typing import Optional


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int


class SourceCitation(BaseModel):
    document_id: str
    filename: str
    chunk_id: str
    score: float
    snippet: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: Optional[int] = None


class QueryResponse(BaseModel):
    query: str
    answer: str
    grounded: bool
    sources: list[SourceCitation]
    reasoning_summary: str
    warnings: list[str] = []
