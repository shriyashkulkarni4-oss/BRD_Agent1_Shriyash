"""Chunking service — splits text into overlapping chunks for embedding."""

from app.config import settings


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict]:
    """Split text into overlapping chunks, respecting sentence boundaries.

    Returns a list of dicts: [{"content": str, "index": int, "char_start": int, "char_end": int}]
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    if not text or not text.strip():
        return []

    text = text.strip()

    # If text is shorter than chunk_size, return as single chunk
    if len(text) <= chunk_size:
        return [{"content": text, "index": 0, "char_start": 0, "char_end": len(text)}]

    # Split into sentences first
    sentences = _split_into_sentences(text)

    chunks = []
    current_chunk: list[str] = []
    current_length = 0
    char_position = 0
    chunk_start = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        # If adding this sentence exceeds chunk_size and we have content, finalize chunk
        if current_length + sentence_len > chunk_size and current_chunk:
            chunk_content = " ".join(current_chunk)
            chunks.append({
                "content": chunk_content,
                "index": len(chunks),
                "char_start": chunk_start,
                "char_end": chunk_start + len(chunk_content),
            })

            # Apply overlap: keep last few sentences that fit within overlap size
            overlap_sentences: list[str] = []
            overlap_len = 0
            for s in reversed(current_chunk):
                if overlap_len + len(s) > chunk_overlap:
                    break
                overlap_sentences.insert(0, s)
                overlap_len += len(s) + 1  # +1 for space

            current_chunk = overlap_sentences
            current_length = sum(len(s) for s in current_chunk) + max(0, len(current_chunk) - 1)
            chunk_start = char_position - current_length

        current_chunk.append(sentence)
        current_length += sentence_len + (1 if len(current_chunk) > 1 else 0)
        char_position += sentence_len + 1  # +1 for space

    # Don't forget the last chunk
    if current_chunk:
        chunk_content = " ".join(current_chunk)
        chunks.append({
            "content": chunk_content,
            "index": len(chunks),
            "char_start": chunk_start,
            "char_end": chunk_start + len(chunk_content),
        })

    return chunks


def _split_into_sentences(text: str) -> list[str]:
    """Simple sentence splitter that respects common abbreviations."""
    import re

    # Split on sentence-ending punctuation followed by space and uppercase
    # This is a pragmatic splitter, not a perfect NLP one
    raw_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)

    sentences = []
    for s in raw_sentences:
        s = s.strip()
        if s:
            sentences.append(s)

    # If no sentence breaks found, fall back to splitting on newlines
    if len(sentences) <= 1:
        new_sentences = []
        for line in text.split("\n"):
            line = line.strip()
            if line:
                new_sentences.append(line)
        sentences = new_sentences

    # Deduplicate (the newline split may overlap)
    if len(sentences) > 1:
        seen = set()
        unique = []
        for s in sentences:
            if s not in seen:
                seen.add(s)
                unique.append(s)
        sentences = unique

    return sentences if sentences else [text]
