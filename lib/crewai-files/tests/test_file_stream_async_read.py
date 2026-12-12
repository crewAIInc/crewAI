"""Async reads of stream-backed files.

Every ``FileSource`` kind is read through ``aread()`` by the provider
uploaders, so a synchronous stream must work there too, and a synchronous
stream must never be classified as an async one.
"""

import io

import pytest

from crewai_files.core.sources import (
    AsyncFileStream,
    FileStream,
    _normalize_source,
)
from crewai_files.core.types import File


class _AsyncReadable:
    async def read(self, size: int = -1) -> bytes:
        return b"async hello"


@pytest.mark.asyncio
async def test_file_stream_aread_returns_content() -> None:
    source = FileStream(stream=io.BytesIO(b"hello"), filename="notes.txt")

    assert await source.aread() == b"hello"
    # Cached, so a second async read returns the same content.
    assert await source.aread() == b"hello"


@pytest.mark.asyncio
async def test_file_wrapper_aread_works_for_stream_source() -> None:
    file = File(source=FileStream(stream=io.BytesIO(b"hello"), filename="notes.txt"))

    assert await file.aread() == b"hello"


@pytest.mark.asyncio
async def test_normalize_source_keeps_sync_stream_synchronous() -> None:
    source = _normalize_source(io.BytesIO(b"hello"))

    assert isinstance(source, FileStream)
    assert await source.aread() == b"hello"


@pytest.mark.asyncio
async def test_normalize_source_wraps_async_readable_as_async_stream() -> None:
    source = _normalize_source(_AsyncReadable())

    assert isinstance(source, AsyncFileStream)
    assert await source.aread() == b"async hello"


def test_async_file_stream_rejects_sync_stream() -> None:
    with pytest.raises(ValueError, match="async read"):
        AsyncFileStream(stream=io.BytesIO(b"hello"))  # type: ignore[arg-type]
