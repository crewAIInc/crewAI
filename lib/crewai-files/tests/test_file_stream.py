"""Tests for FileStream cursor restoration and error handling."""

from __future__ import annotations

from io import BytesIO

from crewai_files import FileStream
import pytest


class _InterruptedFullReadStream(BytesIO):
    """Stream that consumes a byte and raises on full read() until allowed."""

    def __init__(self, initial_bytes: bytes) -> None:
        super().__init__(initial_bytes)
        self.fail_full_read = True

    def read(self, size: int | None = -1) -> bytes:
        if (size is None or size == -1) and self.fail_full_read:
            super().read(1)
            raise OSError("read interrupted")
        return super().read(size)


class _InterruptedHeaderReadStream(BytesIO):
    """Stream that consumes a byte and raises during the header read."""

    def read(self, size: int | None = -1) -> bytes:
        super().read(1)
        raise OSError("header read interrupted")


def test_filestream_read_restores_offset_after_error() -> None:
    stream = _InterruptedFullReadStream(b"abcdef")
    stream.seek(4)
    source = FileStream(stream=stream)
    assert stream.tell() == 4

    with pytest.raises(OSError, match="read interrupted"):
        source.read()

    assert stream.tell() == 4

    # Failed read must not have cached partial data; a subsequent read succeeds.
    stream.fail_full_read = False
    assert source.read() == b"abcdef"
    assert stream.tell() == 4


def test_filestream_init_restores_offset_after_header_read_error() -> None:
    stream = _InterruptedHeaderReadStream(b"abcdef")
    stream.seek(4)

    with pytest.raises(OSError, match="header read interrupted"):
        FileStream(stream=stream)

    assert stream.tell() == 4


def test_filestream_read_chunks_and_cache_preserve_offset() -> None:
    stream = BytesIO(b"abcdef")
    stream.seek(4)
    source = FileStream(stream=stream)
    assert stream.tell() == 4

    assert source.read() == b"abcdef"
    assert stream.tell() == 4
    assert source.read() == b"abcdef"
    assert list(source.read_chunks(chunk_size=2)) == [b"ab", b"cd", b"ef"]
    assert stream.tell() == 4
