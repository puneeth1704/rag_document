import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    chunk_index: int
    source: str


def split_into_sentences(text: str) -> list[str]:
    # Lightweight sentence splitter — avoids pulling in nltk/spacy just for
    # boundary detection, since our chunker only needs approximate splits.
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s for s in sentences if s]


def chunk_text(
    text: str, source: str, chunk_size: int = 500, overlap: int = 50
) -> list[Chunk]:
    """Splits text into overlapping chunks along sentence boundaries.

    chunk_size / overlap are measured in characters, which keeps the
    implementation dependency-free while still respecting sentence
    boundaries so chunks don't cut off mid-thought.
    """
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0
    chunk_index = 0

    for sentence in sentences:
        if current_len + len(sentence) > chunk_size and current:
            chunk_str = " ".join(current)
            chunks.append(Chunk(text=chunk_str, chunk_index=chunk_index, source=source))
            chunk_index += 1

            # Carry the tail of the previous chunk forward for overlap.
            overlap_sentences: list[str] = []
            overlap_len = 0
            for s in reversed(current):
                if overlap_len + len(s) > overlap:
                    break
                overlap_sentences.insert(0, s)
                overlap_len += len(s)
            current = overlap_sentences
            current_len = overlap_len

        current.append(sentence)
        current_len += len(sentence)

    if current:
        chunks.append(
            Chunk(text=" ".join(current), chunk_index=chunk_index, source=source)
        )

    return chunks
