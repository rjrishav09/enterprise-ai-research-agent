"""
Response validation layer.

Sits between the LLM output and the API response. Catches the most common
RAG failure modes cheaply and deterministically (no extra LLM call needed):
- no sources retrieved at all -> flag as not grounded
- LLM claiming certainty despite thin/low-score evidence
- empty / degenerate answers
"""
from dataclasses import dataclass
from app.retrieval.retriever import RetrievedChunk


UNCERTAIN_PHRASES = [
    "don't have enough information",
    "cannot answer",
    "no relevant information",
    "not enough context",
]


@dataclass
class ValidationResult:
    grounded: bool
    warnings: list[str]


def validate_response(answer: str, sources: list[RetrievedChunk]) -> ValidationResult:
    warnings: list[str] = []

    if not sources:
        warnings.append("No sources met the relevance threshold; answer may not be grounded.")
        return ValidationResult(grounded=False, warnings=warnings)

    if not answer or len(answer.strip()) < 5:
        warnings.append("Model returned an empty or degenerate answer.")
        return ValidationResult(grounded=False, warnings=warnings)

    is_explicit_uncertain = any(p in answer.lower() for p in UNCERTAIN_PHRASES)
    avg_score = sum(s.score for s in sources) / len(sources)

    if avg_score < 0.35 and not is_explicit_uncertain:
        warnings.append(
            f"Average retrieval relevance is low ({avg_score:.2f}); treat answer with caution."
        )

    grounded = not is_explicit_uncertain
    return ValidationResult(grounded=grounded, warnings=warnings)
