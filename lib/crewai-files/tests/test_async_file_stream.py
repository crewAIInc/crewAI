"""AsyncFileStream must be treated as a first-class FileSource everywhere."""

from crewai_files.core.sources import AsyncFileStream, is_file_source
from crewai_files.core.types import TextFile, _FileSourceCoercer
from crewai_files.resolution.utils import normalize_input_files
import pytest


class _Stream:
    def __init__(self, data: bytes = b"hello world") -> None:
        self._data = data
        self._pos = 0

    async def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self._data) - self._pos
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk


def _source() -> AsyncFileStream:
    return AsyncFileStream(stream=_Stream(), filename="notes.txt")


def test_is_file_source_and_coercer_accept_async_stream() -> None:
    source = _source()
    assert is_file_source(source)
    assert _FileSourceCoercer._coerce(source) is source
    assert TextFile(source=source).filename == "notes.txt"


def test_normalize_input_files_keeps_async_stream() -> None:
    result = normalize_input_files([_source()])
    assert list(result) == ["notes.txt"]


@pytest.mark.asyncio
async def test_aread_and_aread_chunks_share_the_cache() -> None:
    source = _source()
    assert await source.aread() == b"hello world"
    assert [c async for c in source.aread_chunks(5)] == [b"hello", b" worl", b"d"]

    other = _source()
    assert [c async for c in other.aread_chunks(5)] == [b"hello", b" worl", b"d"]
    assert await other.aread() == b"hello world"
