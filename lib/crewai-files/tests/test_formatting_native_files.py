"""Native file delivery: opt-in translation, no silent drops."""

from __future__ import annotations

import logging
import sys
from types import ModuleType
from typing import Any

from crewai_files import FileBytes, TextFile
from crewai_files.formatting.api import (
    aformat_multimodal_content,
    format_multimodal_content,
)
from crewai_files.processing.exceptions import UnsupportedFileTypeError
import pytest


def _text_file(
    monkeypatch: pytest.MonkeyPatch,
    data: bytes,
    filename: str,
    content_type: str,
) -> TextFile:
    """Build a text file whose MIME type needs no system libmagic."""
    magic_module = ModuleType("magic")

    def fake_from_buffer(*args: object, **kwargs: object) -> str:
        return content_type

    magic_module.from_buffer = fake_from_buffer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "magic", magic_module)
    return TextFile(source=FileBytes(data=data, filename=filename))


def _spy_resolution(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every file the resolver is asked to upload or inline."""
    from crewai_files.formatting import api

    calls: list[str] = []
    original = api.FileResolver.resolve

    def resolve(self: Any, file_input: Any, provider: Any) -> Any:
        calls.append(file_input.name)
        return original(self, file_input, provider)

    monkeypatch.setattr(api.FileResolver, "resolve", resolve)
    return calls


@pytest.mark.parametrize(
    ("provider", "api", "content_type"),
    [
        ("openai", None, "text/csv"),
        ("openai", "responses", "text/csv"),
        ("anthropic", None, "text/plain"),
        ("azure", None, "application/json"),
    ],
)
def test_default_path_warns_instead_of_dropping_silently(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    provider: str,
    api: str | None,
    content_type: str,
) -> None:
    """A file the allow-list rejects must say so in the log."""
    file = _text_file(monkeypatch, b"a,b\n1,2\n", "data.csv", content_type)

    with caplog.at_level(logging.WARNING, logger="crewai_files.formatting.api"):
        blocks = format_multimodal_content({"data.csv": file}, provider, api=api)

    assert blocks == []
    assert any(
        "data.csv" in record.getMessage()
        and "allow-list" in record.getMessage()
        and "native_files=True" in record.getMessage()
        for record in caplog.records
    ), [record.getMessage() for record in caplog.records]


def test_native_files_does_not_warn_about_the_allow_list(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Native delivery bypasses the allow-list, so its fallback warning is wrong."""
    file = _text_file(
        monkeypatch,
        b"col\n1\n",
        "sheet.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    with caplog.at_level(logging.WARNING, logger="crewai_files.formatting.api"):
        format_multimodal_content(
            {"sheet.xlsx": file}, "gemini", native_files=True
        )

    assert not any(
        "allow-list" in record.getMessage() for record in caplog.records
    ), [record.getMessage() for record in caplog.records]


def test_native_files_sends_a_type_the_table_hides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini represents any MIME type, so the table must not decide for it."""
    file = _text_file(
        monkeypatch,
        b"col\n1\n",
        "sheet.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    blocks = format_multimodal_content(
        {"sheet.xlsx": file}, "gemini", native_files=True
    )

    assert len(blocks) == 1
    assert blocks[0]["inlineData"]["mimeType"] == file.content_type


def test_native_files_raises_when_the_api_has_no_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A type with no representation must raise, naming the file."""
    file = _text_file(monkeypatch, b"a,b\n", "data.csv", "text/csv")

    with pytest.raises(UnsupportedFileTypeError) as excinfo:
        format_multimodal_content({"data.csv": file}, "openai", native_files=True)

    assert excinfo.value.file_name == "data.csv"
    assert excinfo.value.content_type == "text/csv"
    assert "openai" in str(excinfo.value)


def test_native_files_calls_no_formatter_for_a_rejected_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rejection must happen before resolution, not after a wasted upload."""
    file = _text_file(monkeypatch, b"a,b\n", "data.csv", "text/csv")
    calls = _spy_resolution(monkeypatch)

    with pytest.raises(UnsupportedFileTypeError):
        format_multimodal_content({"data.csv": file}, "anthropic", native_files=True)

    assert calls == []


def test_native_files_forwards_a_document_bedrock_can_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bedrock builds docx document blocks; the table drops them today."""
    file = _text_file(
        monkeypatch,
        b"docx",
        "report.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    blocks = format_multimodal_content(
        {"report.docx": file}, "bedrock", native_files=True
    )

    assert blocks == [
        {
            "document": {
                "name": "report.docx",
                "format": "docx",
                "source": {"bytes": b"docx"},
            }
        }
    ]


@pytest.mark.parametrize(
    ("provider", "api"),
    [("openai", None), ("anthropic", None), ("bedrock", None)],
)
def test_unchanged_behaviour_for_supported_types(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    api: str | None,
) -> None:
    """native_files=True must not change the block for a supported type."""
    file = _text_file(monkeypatch, b"png", "photo.png", "image/png")

    default_blocks = format_multimodal_content({"photo.png": file}, provider, api=api)
    native_blocks = format_multimodal_content(
        {"photo.png": file}, provider, api=api, native_files=True
    )

    assert default_blocks == native_blocks
    assert default_blocks


@pytest.mark.asyncio
async def test_async_native_files_raises_for_an_unrepresentable_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The async path keeps the same contract."""
    file = _text_file(monkeypatch, b"a,b\n", "data.csv", "text/csv")

    with pytest.raises(UnsupportedFileTypeError) as excinfo:
        await aformat_multimodal_content(
            {"data.csv": file}, "openai", native_files=True
        )

    assert excinfo.value.file_name == "data.csv"
