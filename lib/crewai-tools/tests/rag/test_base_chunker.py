import pytest

from crewai_tools.rag.chunkers.base_chunker import RecursiveCharacterTextSplitter
from crewai_tools.rag.chunkers.text_chunker import TextChunker


def test_overlap_never_pushes_chunk_past_chunk_size():
    # A single retained split larger than the overlap budget used to be
    # kept whole, so the next chunk reached nearly 2x chunk_size.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100, chunk_overlap=80, separators=["\n\n", ""]
    )
    chunks = splitter.split_text("x" * 90 + "\n\n" + "y" * 88)

    assert chunks == ["x" * 90, "\n\n" + "y" * 88]
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_overlap_still_retained_when_it_fits():
    chunker = TextChunker(chunk_size=60, chunk_overlap=10)
    text = "The cat sat on the mat. It was warm. The dog barked loudly. " * 4
    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 60 for chunk in chunks)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-10, 0), (100, -1)],
)
def test_invalid_chunk_parameters_rejected(chunk_size, chunk_overlap):
    with pytest.raises(ValueError, match="Chunk"):
        RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
