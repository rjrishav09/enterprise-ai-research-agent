"""
Chunking layer.

Splits raw document text into overlapping token-bounded chunks so retrieval
returns precise, relevant context instead of whole documents. Overlap avoids
losing meaning at chunk boundaries. Token-based (not char-based) sizing keeps
chunks consistent with what the embedding model / LLM context actually sees.
"""
import re


def _token_count(text: str) -> int:
    """
    Lightweight, dependency-free token approximation (~4 chars/token, the
    same heuristic OpenAI/Anthropic docs use for English text). Avoids a
    hard runtime dependency on downloading tokenizer vocab files from the
    network, which enterprise environments often block by policy anyway.
    Swap for a real tokenizer (tiktoken/anthropic's) if exact counts matter.
    """
    return max(1, len(text) // 4)


def _encode_len(text: str) -> int:
    return _token_count(text)


def _split_sentences(text: str) -> list[str]:
    # simple sentence splitter; good enough for enterprise prose/docs
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p for p in parts if p]


def chunk_text(
    text: str,
    chunk_size_tokens: int = 300,
    overlap_tokens: int = 50,
) -> list[str]:
    """Greedy sentence-packing chunker with token-based size + overlap."""
    sentences = _split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sent_tokens = _encode_len(sentence)
        if current_tokens + sent_tokens > chunk_size_tokens and current:
            chunks.append(" ".join(current))
            # carry overlap forward from the tail of the previous chunk
            overlap_sentences: list[str] = []
            overlap_count = 0
            for s in reversed(current):
                t = _encode_len(s)
                if overlap_count + t > overlap_tokens:
                    break
                overlap_sentences.insert(0, s)
                overlap_count += t
            current = overlap_sentences
            current_tokens = overlap_count

        current.append(sentence)
        current_tokens += sent_tokens

    if current:
        chunks.append(" ".join(current))

    return chunks
