"""Tests for AsyncFileStream cached and incremental chunked reads."""

from __future__ import annotations

import asyncio
from io import BytesIO

from crewai_files.core.sources import AsyncFileStream


class _AsyncBytesStream:
    """Minimal async stream that can only be read once to the end."""

    def __init__(self, data: bytes) -> None:
        self._buffer = BytesIO(data)

    async def read(self, size: int = -1) -> bytes:
        return self._buffer.read(size)


def test_aread_chunks_uses_cached_content_after_aread() -> None:
    async def scenario() -> tuple[bytes, list[bytes]]:
        source = AsyncFileStream(stream=_AsyncBytesStream(b"abcdefg"), filename="notes.txt")
        content = await source.aread()
        chunks = [chunk async for chunk in source.aread_chunks(3)]
        return content, chunks

    assert asyncio.run(scenario()) == (b"abcdefg", [b"abc", b"def", b"g"])


def test_aread_chunks_yields_nothing_for_empty_cached_content() -> None:
    async def scenario() -> list[bytes]:
        source = AsyncFileStream(stream=_AsyncBytesStream(b""), filename="empty.txt")
        assert await source.aread() == b""
        return [chunk async for chunk in source.aread_chunks(3)]

    assert asyncio.run(scenario()) == []


def test_aread_chunks_streams_uncached_stream_incrementally() -> None:
    async def scenario() -> list[bytes]:
        source = AsyncFileStream(stream=_AsyncBytesStream(b"abcdefg"), filename="notes.txt")
        return [chunk async for chunk in source.aread_chunks(3)]

    assert asyncio.run(scenario()) == [b"abc", b"def", b"g"]
