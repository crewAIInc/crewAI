"""Per-file choice of native delivery: translation without a silent allow-list veto."""

from __future__ import annotations

import logging
import sys
from types import ModuleType
from typing import Any

from crewai_files import FileBytes, ImageFile, TextFile
from crewai_files.formatting.api import (
    aformat_multimodal_content,
    format_multimodal_content,
)
from crewai_files.processing.exceptions import UnsupportedFileTypeError
from crewai_files.resolution.resolver import FileResolver
import pytest


DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff"
    b"?\x00\x05\xfe\x02\xfe\xa7\x9a\xa0\xa0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _file(
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    content_type: str,
    *,
    native: bool | None = None,
    data: bytes = b"data",
) -> TextFile:
    """Build a file whose MIME type needs no system libmagic."""
    magic_module = ModuleType("magic")

    def fake_from_buffer(*args: object, **kwargs: object) -> str:
        return content_type

    magic_module.from_buffer = fake_from_buffer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "magic", magic_module)
    return TextFile(source=FileBytes(data=data, filename=filename), native=native)


class TestNativeField:
    def test_defaults_to_none(self) -> None:
        file = TextFile(source=FileBytes(data=b"a", filename="a.txt"))

        assert file.native is None

    def test_accepts_true_and_false(self) -> None:
        source = FileBytes(data=b"a", filename="a.txt")

        assert TextFile(source=source, native=True).native is True
        assert TextFile(source=source, native=False).native is False


class TestDefaultPathIsUnchangedButNoLongerSilent:
    def test_a_file_the_allow_list_drops_is_still_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv = _file(monkeypatch, "data.csv", "text/csv")

        assert format_multimodal_content({"data": csv}, "openai") == []

    def test_the_drop_is_logged_with_a_way_out(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        csv = _file(monkeypatch, "data.csv", "text/csv")

        with caplog.at_level(logging.WARNING, logger="crewai_files"):
            format_multimodal_content({"data": csv}, "openai")

        message = " ".join(record.getMessage() for record in caplog.records)
        assert "data" in message
        assert "text/csv" in message
        assert "native=True" in message

    def test_a_file_the_allow_list_accepts_logs_nothing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        image = ImageFile(source=FileBytes(data=PNG, filename="pixel.png"))

        with caplog.at_level(logging.WARNING, logger="crewai_files"):
            blocks = format_multimodal_content({"pixel": image}, "openai")

        assert len(blocks) == 1
        assert caplog.records == []


class TestNativeTrue:
    def test_a_type_the_provider_cannot_represent_raises_naming_the_file(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv = _file(monkeypatch, "data.csv", "text/csv", native=True)

        with pytest.raises(UnsupportedFileTypeError) as error:
            format_multimodal_content({"data": csv}, "openai")

        assert error.value.file_name == "data"
        assert error.value.content_type == "text/csv"

    def test_the_rejection_happens_before_the_file_is_resolved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Resolving can upload, so a rejected file must not be sent anywhere first."""
        csv = _file(monkeypatch, "data.csv", "text/csv", native=True)

        def fail(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("a rejected file must not be resolved")

        monkeypatch.setattr(FileResolver, "resolve", fail)
        monkeypatch.setattr(FileResolver, "aresolve_files", fail)

        with pytest.raises(UnsupportedFileTypeError):
            format_multimodal_content({"data": csv}, "openai")

    def test_the_provider_decides_for_a_type_the_table_hides_on_bedrock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docx = _file(monkeypatch, "report.docx", DOCX, native=True)

        blocks = format_multimodal_content({"report": docx}, "bedrock")

        assert blocks == [
            {
                "document": {
                    "name": "report",
                    "format": "docx",
                    "source": {"bytes": b"data"},
                }
            }
        ]

    def test_the_same_file_without_the_flag_is_still_dropped_on_bedrock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docx = _file(monkeypatch, "report.docx", DOCX)

        assert format_multimodal_content({"report": docx}, "bedrock") == []

    def test_gemini_forwards_a_type_the_table_hides(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        xlsx = _file(monkeypatch, "book.xlsx", XLSX, native=True)

        blocks = format_multimodal_content({"book": xlsx}, "gemini")

        assert len(blocks) == 1
        assert XLSX in str(blocks[0])

    def test_a_type_the_table_accepts_gives_the_same_block_as_the_default(
        self,
    ) -> None:
        plain = ImageFile(source=FileBytes(data=PNG, filename="pixel.png"))
        native = ImageFile(
            source=FileBytes(data=PNG, filename="pixel.png"), native=True
        )

        assert format_multimodal_content(
            {"pixel": native}, "openai"
        ) == format_multimodal_content({"pixel": plain}, "openai")

    def test_one_unrepresentable_file_rejects_the_whole_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dropping only that file would be the silent drop this option removes."""
        image = ImageFile(source=FileBytes(data=PNG, filename="pixel.png"))
        csv = _file(monkeypatch, "data.csv", "text/csv", native=True)

        with pytest.raises(UnsupportedFileTypeError):
            format_multimodal_content({"pixel": image, "data": csv}, "openai")


class TestNativeFalse:
    def test_a_file_the_table_accepts_is_kept_out_of_the_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Declining native delivery sends the file through read_file instead."""
        csv = _file(monkeypatch, "data.csv", "text/csv", native=False)

        assert format_multimodal_content({"data": csv}, "bedrock") == []

    def test_declining_is_not_logged_as_a_drop(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        csv = _file(monkeypatch, "data.csv", "text/csv", native=False)

        with caplog.at_level(logging.WARNING, logger="crewai_files"):
            format_multimodal_content({"data": csv}, "bedrock")

        assert caplog.records == []


class TestAsync:
    @pytest.mark.asyncio
    async def test_native_true_raises_for_an_unrepresentable_type(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv = _file(monkeypatch, "data.csv", "text/csv", native=True)

        with pytest.raises(UnsupportedFileTypeError) as error:
            await aformat_multimodal_content({"data": csv}, "openai")

        assert error.value.file_name == "data"

    @pytest.mark.asyncio
    async def test_native_true_sends_what_the_provider_can_represent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docx = _file(monkeypatch, "report.docx", DOCX, native=True)

        blocks = await aformat_multimodal_content({"report": docx}, "bedrock")

        assert [block["document"]["format"] for block in blocks] == ["docx"]

    @pytest.mark.asyncio
    async def test_native_false_keeps_the_file_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv = _file(monkeypatch, "data.csv", "text/csv", native=False)

        assert await aformat_multimodal_content({"data": csv}, "bedrock") == []


class TestChoiceSurvivesProcessing:
    def test_a_file_the_processor_rewrites_keeps_its_choice(self) -> None:
        """Resizing builds a new file; it must carry the caller's choice."""
        pytest.importorskip("PIL")
        from io import BytesIO

        from PIL import Image
        from crewai_files.processing.constraints import (
            ImageConstraints,
            ProviderConstraints,
        )
        from crewai_files.processing.processor import FileProcessor

        buffer = BytesIO()
        Image.new("RGB", (400, 400), "red").save(buffer, format="PNG")
        image = ImageFile(
            source=FileBytes(data=buffer.getvalue(), filename="big.png"),
            native=True,
        )
        processor = FileProcessor(
            constraints=ProviderConstraints(
                name="openai",
                image=ImageConstraints(
                    max_size_bytes=10_000_000, max_width=100, max_height=100
                ),
            )
        )

        processed = processor.process_files({"big": image})

        assert processed["big"] is not image
        assert processed["big"].native is True
