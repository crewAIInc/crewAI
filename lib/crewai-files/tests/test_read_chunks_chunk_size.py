"""Non-positive chunk sizes must be rejected instead of dropping data."""

import io

from crewai_files.core.sources import FileBytes, FilePath, FileStream
from crewai_files.uploaders.openai import OpenAIFileUploader
import pytest


@pytest.mark.parametrize("chunk_size", [0, -1, -65536])
def test_file_bytes_rejects_non_positive_chunk_size(chunk_size: int) -> None:
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        list(FileBytes(data=b"hello").read_chunks(chunk_size))


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_file_stream_rejects_non_positive_chunk_size(chunk_size: int) -> None:
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        list(FileStream(stream=io.BytesIO(b"hello")).read_chunks(chunk_size))


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_file_path_rejects_non_positive_chunk_size(chunk_size: int, tmp_path) -> None:
    path = tmp_path / "hello.txt"
    path.write_bytes(b"hello")
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        list(FilePath(path=path).read_chunks(chunk_size))


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_size", [0, -1])
async def test_file_bytes_aread_chunks_rejects_non_positive(
    chunk_size: int,
) -> None:
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        [chunk async for chunk in FileBytes(data=b"hello").aread_chunks(chunk_size)]


def test_positive_chunk_size_still_chunks() -> None:
    assert list(FileBytes(data=b"hello").read_chunks(2)) == [b"he", b"ll", b"o"]
    assert list(FileStream(stream=io.BytesIO(b"hello")).read_chunks(5)) == [b"hello"]


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_openai_uploader_rejects_non_positive_chunk_size(chunk_size: int) -> None:
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        OpenAIFileUploader(api_key="test", chunk_size=chunk_size)
