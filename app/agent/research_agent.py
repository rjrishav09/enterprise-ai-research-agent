"""
Research Agent — the orchestration layer.

This is the "brain" that ties retrieval + LLM + validation together into
one coherent flow (Q37/Q38 information flow). It deliberately contains no
provider-specific or store-specific code — it only talks to the retriever
and LLM service through their abstractions, which is what keeps this class
stable while everything underneath it can change.
"""
from app.retrieval.retriever import Retriever, RetrievedChunk
from app.llm.llm_service import LLMService
from app.validation.validator import validate_response
from app.models.schemas import SourceCitation, QueryResponse


class ResearchAgent:
    def __init__(self):
        self.retriever = Retriever()
        self.llm = LLMService()

    def _build_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        context_block = "\n\n".join(
            f"[Source: {c.filename} | chunk {c.chunk_id} | relevance {c.score:.2f}]\n{c.text}"
            for c in chunks
        )
        return f"CONTEXT:\n{context_block}\n\nQUESTION:\n{query}"

    def answer(self, query: str, top_k: int | None = None) -> QueryResponse:
        # 1. Retrieve
        chunks = self.retriever.retrieve(query, top_k=top_k)

        # 2. Reason (LLM grounded in retrieved context only)
        prompt = self._build_prompt(query, chunks)
        raw_answer = self.llm.generate(prompt)

        # 3. Validate
        validation = validate_response(raw_answer, chunks)

        sources = [
            SourceCitation(
                document_id=c.document_id,
                filename=c.filename,
                chunk_id=c.chunk_id,
                score=round(c.score, 4),
                snippet=c.text[:200],
            )
            for c in chunks
        ]

        reasoning_summary = (
            f"Retrieved {len(chunks)} chunk(s) above the relevance threshold "
            f"from {len({c.filename for c in chunks})} document(s); "
            f"generated a grounded answer constrained to that context."
            if chunks
            else "No chunks met the relevance threshold; answer generated without grounded context."
        )

        return QueryResponse(
            query=query,
            answer=raw_answer,
            grounded=validation.grounded,
            sources=sources,
            reasoning_summary=reasoning_summary,
            warnings=validation.warnings,
        )
