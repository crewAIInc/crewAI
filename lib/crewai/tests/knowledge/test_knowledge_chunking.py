"""Chunking shared by the built-in knowledge sources."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.knowledge.source.text_file_knowledge_source import (
    TextFileKnowledgeSource,
)


def _chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    source = StringKnowledgeSource(
        content=text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return source._chunk_text(text)


def test_text_shorter_than_a_chunk_is_stored_once() -> None:
    text = "x" * 3900

    assert _chunks(text, chunk_size=4000, chunk_overlap=200) == [text]


def test_last_chunk_is_not_the_tail_of_the_previous_one() -> None:
    text = "abcdefghijklmnopqrstuvwxyz" * 2

    assert _chunks(text[:48], chunk_size=20, chunk_overlap=5) == [
        text[0:20],
        text[15:35],
        text[30:48],
    ]


def test_empty_text_has_no_chunks() -> None:
    assert _chunks("", chunk_size=10, chunk_overlap=3) == []


@pytest.mark.parametrize("chunk_overlap", [0, 3, 9])
def test_chunks_cover_the_text_and_only_the_last_reaches_its_end(
    chunk_overlap: int,
) -> None:
    chunk_size = 10
    step = chunk_size - chunk_overlap
    for length in range(1, 60):
        text = "".join(chr(ord("a") + i % 26) for i in range(length))

        chunks = _chunks(text, chunk_size, chunk_overlap)

        assert "".join(c[:step] for c in chunks[:-1]) + chunks[-1] == text
        assert all(
            i * step + len(chunk) < length for i, chunk in enumerate(chunks[:-1])
        )


def _recording_storage() -> tuple[MagicMock, list[list[str]]]:
    """Storage mock that snapshots each save, since sources pass their live list."""
    saved: list[list[str]] = []
    storage = MagicMock()
    storage.save.side_effect = lambda docs: saved.append(list(docs))

    async def _asave(docs: list[str]) -> None:
        saved.append(list(docs))

    storage.asave = AsyncMock(side_effect=_asave)
    return storage, saved


def test_repeated_add_does_not_accumulate_chunks() -> None:
    """Every kickoff re-adds the same source objects; chunks must not pile up."""
    storage, saved = _recording_storage()
    source = StringKnowledgeSource(content="alpha beta gamma")
    source.storage = storage

    source.add()
    source.add()
    source.add()

    assert source.chunks == ["alpha beta gamma"]
    assert saved == [["alpha beta gamma"]] * 3


@pytest.mark.asyncio
async def test_repeated_aadd_does_not_accumulate_chunks() -> None:
    storage, saved = _recording_storage()
    source = StringKnowledgeSource(content="alpha beta gamma")
    source.storage = storage

    await source.aadd()
    await source.aadd()

    assert source.chunks == ["alpha beta gamma"]
    assert saved == [["alpha beta gamma"]] * 2


def test_repeated_add_keeps_every_file_once(tmp_path: Path) -> None:
    """Multi-file sources accumulate within one add(), never across calls."""
    first = tmp_path / "first.txt"
    first.write_text("first file content")
    second = tmp_path / "second.txt"
    second.write_text("second file content")

    storage, saved = _recording_storage()
    source = TextFileKnowledgeSource(file_paths=[first, second])
    source.storage = storage

    source.add()
    source.add()

    assert source.chunks == ["first file content", "second file content"]
    assert saved == [["first file content", "second file content"]] * 2
