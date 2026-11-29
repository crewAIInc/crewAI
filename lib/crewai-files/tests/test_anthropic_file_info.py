"""The Anthropic uploader reports the metadata the SDK actually exposes."""

import datetime
from types import SimpleNamespace

from anthropic.types.beta import FileMetadata
from crewai_files.uploaders.anthropic import AnthropicFileUploader


def _metadata(file_id: str) -> FileMetadata:
    return FileMetadata(
        id=file_id,
        created_at=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        filename="notes.txt",
        mime_type="text/plain",
        size_bytes=12,
        type="file",
    )


def test_get_file_info_reads_the_sdk_metadata() -> None:
    client = SimpleNamespace(
        beta=SimpleNamespace(
            files=SimpleNamespace(retrieve=lambda file_id: _metadata(file_id))
        )
    )
    uploader = AnthropicFileUploader(client=client)

    info = uploader.get_file_info("file_1")

    assert info is not None
    assert info["id"] == "file_1"
    assert info["filename"] == "notes.txt"
    assert info["mime_type"] == "text/plain"
    assert info["size_bytes"] == 12


def test_list_files_reads_every_sdk_metadata() -> None:
    page = SimpleNamespace(data=[_metadata("file_1"), _metadata("file_2")])
    client = SimpleNamespace(
        beta=SimpleNamespace(files=SimpleNamespace(list=lambda: page))
    )
    uploader = AnthropicFileUploader(client=client)

    files = uploader.list_files()

    assert [file["id"] for file in files] == ["file_1", "file_2"]
    assert files[0]["mime_type"] == "text/plain"
