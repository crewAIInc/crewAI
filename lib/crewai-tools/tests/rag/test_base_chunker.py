"""Tests for BaseChunker merge/overlap behavior."""

from crewai_tools.rag.chunkers.base_chunker import BaseChunker


def test_merged_chunks_never_exceed_chunk_size() -> None:
    """Overlap retention must not push a merged chunk past chunk_size."""
    chunker = BaseChunker(chunk_size=10, chunk_overlap=5, separators=[" "])

    chunks = chunker.chunk("aaaaaaaaa bbbbbbbbb ccccccccc")

    assert chunks
    assert all(len(chunk) <= 10 for chunk in chunks)


def test_overlap_still_carries_previous_content() -> None:
    chunker = BaseChunker(chunk_size=20, chunk_overlap=8, separators=[" "])
    text = " ".join(f"word{i:02d}" for i in range(12))

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 20 for chunk in chunks)
    # Consecutive chunks share overlapped words.
    assert set(chunks[0].split()) & set(chunks[1].split())
