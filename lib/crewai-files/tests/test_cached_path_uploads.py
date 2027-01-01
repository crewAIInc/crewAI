"""Uploads and upload-cache lookups use a path source's cached bytes."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from crewai_files import FileBytes, TextFile
from crewai_files.cache.upload_cache import UploadCache
from crewai_files.uploaders.bedrock import BedrockFileUploader
from crewai_files.uploaders.gemini import GeminiFileUploader
from crewai_files.uploaders.openai import OpenAIFileUploader
import pytest


@pytest.fixture
def cached_file(tmp_path: Path) -> TextFile:
    path = tmp_path / "notes.txt"
    path.write_bytes(b"original")
    file = TextFile(source=path)
    assert file.read() == b"original"
    path.write_bytes(b"changed report")
    return file


def test_upload_cache_matches_cached_bytes(cached_file: TextFile) -> None:
    cache = UploadCache()
    cache.set(file=cached_file, provider="openai", file_id="original-id")

    original = TextFile(source=FileBytes(data=b"original", filename="notes.txt"))
    changed = TextFile(source=FileBytes(data=b"changed report", filename="notes.txt"))
    result = cache.get(original, "openai")
    assert result is not None and result.file_id == "original-id"
    assert cache.get(changed, "openai") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_openai_multipart_uses_cached_size_and_bytes(
    cached_file: TextFile, monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    monkeypatch.setattr("crewai_files.uploaders.openai.FILES_API_MAX_SIZE", 2)
    client = MagicMock()
    mock_call = AsyncMock if asynchronous else MagicMock
    uploaded: list[bytes] = []

    def upload_part(*, upload_id, data):
        uploaded.append(data.read())
        return SimpleNamespace(id=str(len(uploaded)))

    client.uploads.create = mock_call(return_value=SimpleNamespace(id="upload"))
    client.uploads.parts.create = mock_call(side_effect=upload_part)
    client.uploads.complete = mock_call(
        return_value=SimpleNamespace(file=SimpleNamespace(id="file"))
    )
    uploader = OpenAIFileUploader(client=client, async_client=client, chunk_size=3)
    result = (
        await uploader.aupload(cached_file)
        if asynchronous
        else uploader.upload(cached_file)
    )

    assert result.file_id == "file"
    assert client.uploads.create.call_args.kwargs["bytes"] == len(b"original")
    assert uploaded == [b"ori", b"gin", b"al"]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_gemini_upload_uses_cached_bytes(
    cached_file: TextFile, asynchronous: bool
) -> None:
    client = MagicMock()
    uploaded: list[bytes] = []

    def upload(*, file, config):
        uploaded.append(file.read_bytes() if isinstance(file, Path) else file.read())
        return SimpleNamespace(name="files/test", uri="https://example.com/file")

    client.files.upload = MagicMock(side_effect=upload)
    client.aio.files.upload = AsyncMock(side_effect=upload)
    uploader = GeminiFileUploader(client=client)
    if asynchronous:
        await uploader.aupload(cached_file)
    else:
        uploader.upload(cached_file)

    assert uploaded == [b"original"]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_bedrock_upload_uses_cached_bytes_and_hash(
    cached_file: TextFile, monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    monkeypatch.setattr(
        BedrockFileUploader, "_get_transfer_config", staticmethod(lambda: None)
    )
    client = MagicMock()
    uploaded: list[bytes] = []

    def upload_fileobj(fileobj, bucket, key, **kwargs):
        uploaded.append(fileobj.read())

    async def aupload_fileobj(fileobj, bucket, key, **kwargs):
        data = fileobj.read()
        if not isinstance(data, bytes):
            data = await data
        uploaded.append(data)

    client.upload_fileobj = (
        AsyncMock(side_effect=aupload_fileobj)
        if asynchronous
        else MagicMock(side_effect=upload_fileobj)
    )
    session = MagicMock()
    session.client.return_value.__aenter__.return_value = client
    uploader = BedrockFileUploader(
        bucket_name="bucket", client=client, async_client=session
    )
    result = (
        await uploader.aupload(cached_file)
        if asynchronous
        else uploader.upload(cached_file)
    )

    assert uploaded == [b"original"]
    assert (
        result.file_id
        == f"crewai-files/{sha256(b'original').hexdigest()[:16]}_notes.txt"
    )
