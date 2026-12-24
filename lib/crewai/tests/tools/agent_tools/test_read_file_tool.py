"""Unit tests for ReadFileTool."""

import base64
import io
from pathlib import Path
import re
import struct
import sys
import tracemalloc
import zipfile
import zlib

from crewai.tools.agent_tools import read_file_tool
from crewai.tools.agent_tools.read_file_tool import ReadFileTool
from crewai_files import File, ImageFile, PDFFile, TextFile
from crewai_files.core.sources import FileBytes
import openpyxl
import pytest


TEST_FIXTURES_DIR = (
    Path(__file__).parent.parent.parent.parent.parent
    / "crewai-files"
    / "tests"
    / "fixtures"
)


class TestReadFileTool:
    """Tests for ReadFileTool."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.tool = ReadFileTool()

    def test_tool_metadata(self) -> None:
        """Test tool has correct name and description."""
        assert self.tool.name == "read_file"
        assert "Read content from an input file" in self.tool.description

    def test_run_no_files_available(self) -> None:
        """Test _run returns message when no files are set."""
        result = self.tool._run(file_name="any.txt")
        assert result == "No input files available."

    def test_run_file_not_found(self) -> None:
        """Test _run returns message when file not found."""
        self.tool.set_files({"doc.txt": TextFile(source=b"content")})

        result = self.tool._run(file_name="missing.txt")

        assert "File 'missing.txt' not found" in result
        assert "doc.txt" in result

    def test_run_text_file(self) -> None:
        """Test reading a text file returns decoded content."""
        text_content = "Hello, this is text content!"
        self.tool.set_files({"readme.txt": TextFile(source=text_content.encode())})

        result = self.tool._run(file_name="readme.txt")

        assert result == text_content

    def test_run_json_file(self) -> None:
        """Test reading a JSON file returns decoded content."""
        json_content = '{"key": "value"}'
        self.tool.set_files({"data.json": TextFile(source=json_content.encode())})

        result = self.tool._run(file_name="data.json")

        assert result == json_content

    def test_run_non_utf8_text_file_returns_base64(self) -> None:
        """A declared text file with non-UTF-8 bytes falls back to base64.

        Latin-1/Windows-1252 text (e.g. b"caf\\xe9") is identified as
        text/plain by name, so decoding it as UTF-8 used to raise
        UnicodeDecodeError out of the tool call instead of returning a
        readable result.
        """
        data = b"caf\xe9"
        self.tool.set_files(
            {"notes.txt": TextFile(source=FileBytes(data=data, filename="notes.txt"))}
        )

        result = self.tool._run(file_name="notes.txt")

        assert "[Binary file: notes.txt" in result
        assert "Base64: " in result
        assert base64.b64decode(result.split("Base64: ")[1]) == data

    def test_run_text_file_with_nul_bytes_returns_base64(self) -> None:
        """Declared text containing NUL bytes is treated as binary.

        _as_text rejects NULs, so such a file flips from the old raw
        passthrough to the base64 result; pin that behaviour.
        """
        data = b"a\x00b"
        self.tool.set_files(
            {"notes.txt": TextFile(source=FileBytes(data=data, filename="notes.txt"))}
        )

        result = self.tool._run(file_name="notes.txt")

        assert "[Binary file: notes.txt" in result
        assert base64.b64decode(result.split("Base64: ")[1]) == data

    def test_run_binary_file_returns_base64(self) -> None:
        """Test reading a binary file returns base64 encoded content."""
        # Minimal valid PNG structure for proper MIME detection
        png_bytes = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR"
            b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
            b"\x90wS\xde"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        self.tool.set_files({"image.png": ImageFile(source=png_bytes)})

        result = self.tool._run(file_name="image.png")

        assert "[Binary file:" in result
        assert "image/png" in result
        assert "Base64:" in result

        b64_part = result.split("Base64: ")[1]
        decoded = base64.b64decode(b64_part)
        assert decoded == png_bytes

    def test_run_pdf_file_returns_extracted_text(self) -> None:
        """Test reading a PDF file returns extracted text instead of base64."""
        pdf_bytes = (TEST_FIXTURES_DIR / "agents.pdf").read_bytes()
        self.tool.set_files({"doc.pdf": PDFFile(source=pdf_bytes)})

        result = self.tool._run(file_name="doc.pdf")

        assert "Base64:" not in result
        assert "agents" in result.lower()

    def test_set_files_none(self) -> None:
        """Test setting files to None."""
        self.tool.set_files({"doc": TextFile(source=b"content")})
        self.tool.set_files(None)

        result = self.tool._run(file_name="doc")

        assert result == "No input files available."

    def test_run_multiple_files(self) -> None:
        """Test tool can access multiple files."""
        self.tool.set_files(
            {
                "file1.txt": TextFile(source=b"content 1"),
                "file2.txt": TextFile(source=b"content 2"),
                "file3.txt": TextFile(source=b"content 3"),
            }
        )

        assert self.tool._run(file_name="file1.txt") == "content 1"
        assert self.tool._run(file_name="file2.txt") == "content 2"
        assert self.tool._run(file_name="file3.txt") == "content 3"

    def test_run_with_kwargs(self) -> None:
        """Test _run ignores extra kwargs."""
        self.tool.set_files({"doc.txt": TextFile(source=b"content")})

        result = self.tool._run(file_name="doc.txt", extra_arg="ignored")

        assert result == "content"

    def test_args_schema(self) -> None:
        """Test that args_schema is properly defined."""
        schema = self.tool.args_schema

        assert "file_name" in schema.model_fields
        assert schema.model_fields["file_name"].is_required()


def _docx_bytes(*paragraphs: str, doctype: bool = False) -> bytes:
    """A minimal Word document, one paragraph per argument."""
    body = "".join(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in paragraphs)
    declaration = '<!DOCTYPE d [<!ENTITY e "x">]>' if doctype else ""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "word/document.xml",
            f'<?xml version="1.0"?>{declaration}<w:document xmlns:w="http://schemas.'
            'openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            f"{body}</w:body></w:document>",
        )
    return buffer.getvalue()


def _xlsx_bytes() -> bytes:
    """A two-sheet Excel workbook."""
    from openpyxl import Workbook

    workbook = Workbook()
    first = workbook.active
    first.title = "Animals"
    first.append(["name", "animal"])
    first.append(["first", "OTTER"])
    second = workbook.create_sheet("Totals")
    second.append(["count", 2])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _rewritten(package: bytes, member: str, change) -> bytes:
    """The package with one member's bytes passed through *change*."""
    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(package)) as archive,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as output,
    ):
        for info in archive.infolist():
            payload = archive.read(info.filename)
            output.writestr(
                info, change(payload) if info.filename == member else payload
            )
    return out.getvalue()


def _with_utf16_dtd(xml: bytes) -> bytes:
    """The same XML, as UTF-16, declaring a DTD with an entity."""
    text = xml.decode("utf-8")
    text = re.sub(r"^<\?xml[^>]*\?>", "", text)
    return (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<!DOCTYPE d [<!ENTITY e "EXPANDED">]>' + text
    ).encode("utf-16")


def _forged_dimension_xlsx() -> bytes:
    """A small workbook whose sheet declares Excel's largest size."""
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet["A1"] = "header"
    sheet["B100000"] = "stray"
    buffer = io.BytesIO()
    workbook.save(buffer)
    return _rewritten(
        buffer.getvalue(),
        "xl/worksheets/sheet1.xml",
        lambda xml: re.sub(
            rb'<dimension ref="[^"]*"', b'<dimension ref="A1:XFD1048576"', xml
        ),
    )


def _forged_size_package(
    part: str, others: tuple[str, ...], real_mb: int, declared: int
) -> bytes:
    """A package whose *part* declares *declared* bytes, and a CRC to match.

    Unpacked in one step the part is *real_mb* MB; read a chunk at a time it
    ends, with a good CRC, after *declared* bytes.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        with archive.open(part, "w") as member:
            for _ in range(real_mb):
                member.write(b"A" * (1024 * 1024))
        for name in others:
            archive.writestr(name, b"<x/>")
    data = bytearray(buffer.getvalue())
    crc = zlib.crc32(b"A" * declared)
    local = data.find(b"PK\x03\x04")
    struct.pack_into("<I", data, local + 14, crc)
    struct.pack_into("<I", data, local + 22, declared)
    central = data.find(b"PK\x01\x02")
    struct.pack_into("<I", data, central + 16, crc)
    struct.pack_into("<I", data, central + 24, declared)
    return bytes(data)


def _sent_by_a_runtime(data: bytes) -> File:
    """A file as a deployment runtime builds it: bytes named with no extension."""
    return File(source=FileBytes(data=data, filename="document_1"))


class TestReadFileToolOfficeAndCsv:
    """Word, Excel and CSV files read back as text, whatever their content type."""

    def setup_method(self) -> None:
        self.tool = ReadFileTool()

    def test_word_document_reads_as_text(self) -> None:
        self.tool.set_files(
            {"memo": _sent_by_a_runtime(_docx_bytes("BLUE HERON", "second line"))}
        )

        assert self.tool._run(file_name="memo") == "BLUE HERON\nsecond line"

    def test_excel_workbook_reads_each_sheet_as_rows(self) -> None:
        self.tool.set_files({"ledger": _sent_by_a_runtime(_xlsx_bytes())})

        result = self.tool._run(file_name="ledger")

        assert "Sheet: Animals\nname,animal\nfirst,OTTER" in result
        assert "Sheet: Totals\ncount,2" in result

    def test_csv_reads_as_text_by_name_or_bytes(self) -> None:
        rows = b"name,animal\nfirst,FALCON\n"
        self.tool.set_files(
            {
                "named": File(source=FileBytes(data=rows, filename="rows.csv")),
                "unnamed": _sent_by_a_runtime(rows),
            }
        )

        assert self.tool._run(file_name="named") == rows.decode()
        assert self.tool._run(file_name="unnamed") == rows.decode()

    def test_text_given_another_type_reads_as_text(self) -> None:
        self.tool.set_files(
            {"rows": File(source=FileBytes(data=b"a,b\n1,2\n", filename="rows.bin"))}
        )

        assert self.tool._run(file_name="rows") == "a,b\n1,2\n"

    def test_nested_paragraphs_read_their_text_once(self) -> None:
        """300 paragraphs deep around one run: its text comes back once."""
        ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        xml = (
            f'<w:document xmlns:w="{ns}"><w:body>'
            + "<w:p>" * 300
            + "<w:r><w:t>"
            + "Q" * 500_000
            + "</w:t></w:r>"
            + "</w:p>" * 300
            + "</w:body></w:document>"
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("word/document.xml", xml)
        self.tool.set_files({"memo": _sent_by_a_runtime(buffer.getvalue())})

        tracemalloc.start()
        try:
            result = self.tool._run(file_name="memo")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert result.count("Q") == 500_000
        assert peak < 32 * 1024 * 1024

    def test_word_text_stops_at_the_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(read_file_tool, "_MAX_TEXT_CHARS", 1_000)
        memo = _docx_bytes(*(["x" * 300] * 10))
        self.tool.set_files({"memo": _sent_by_a_runtime(memo)})

        result = self.tool._run(file_name="memo")

        assert result.count("x") < 1_000
        assert result.endswith("[Truncated: the document is too large to read in full]")

    def test_word_document_declaring_a_dtd_is_refused(self) -> None:
        self.tool.set_files(
            {"memo": _sent_by_a_runtime(_docx_bytes("x", doctype=True))}
        )

        assert "declares a DTD" in self.tool._run(file_name="memo")

    def test_word_document_declaring_a_dtd_in_utf16_is_refused(self) -> None:
        memo = _rewritten(_docx_bytes("x"), "word/document.xml", _with_utf16_dtd)
        self.tool.set_files({"memo": _sent_by_a_runtime(memo)})

        assert "declares a DTD" in self.tool._run(file_name="memo")

    def test_excel_workbook_declaring_a_dtd_in_any_part_is_refused(self) -> None:
        for part in ("xl/worksheets/sheet1.xml", "xl/workbook.xml", "_rels/.rels"):
            ledger = _rewritten(_xlsx_bytes(), part, _with_utf16_dtd)
            self.tool.set_files({"ledger": _sent_by_a_runtime(ledger)})

            result = self.tool._run(file_name="ledger")

            assert "declares a DTD" in result, part
            assert "EXPANDED" not in result

    def test_a_part_expat_cant_read_but_another_parser_could_is_refused(
        self,
    ) -> None:
        """UTF-32 fails in expat before its DTD; lxml would read it."""
        utf32 = (
            '<?xml version="1.0" encoding="UTF-32"?>'
            '<!DOCTYPE d [<!ENTITY e "EXPANDED">]><d>&e;</d>'
        ).encode("utf-32")
        for name in ("xl/worksheets/sheet9.bin", "xl/custom.xml"):
            buffer = io.BytesIO(_xlsx_bytes())
            with zipfile.ZipFile(buffer, "a") as archive:
                archive.writestr(name, utf32)
            self.tool.set_files({"ledger": _sent_by_a_runtime(buffer.getvalue())})

            result = self.tool._run(file_name="ledger")

            assert "declares a DTD" in result, name
            assert "EXPANDED" not in result

    def test_a_broken_sheet_is_reported_not_raised(self) -> None:
        """A sheet is parsed only as its rows are read; a broken one says so."""
        broken = _rewritten(
            _xlsx_bytes(), "xl/worksheets/sheet1.xml", lambda xml: xml[: len(xml) // 2]
        )
        self.tool.set_files({"ledger": _sent_by_a_runtime(broken)})

        result = self.tool._run(file_name="ledger")

        assert result.startswith("Unable to read Excel workbook ")
        assert "unclosed token" in result

    def test_binary_parts_dont_stop_a_workbook_being_read(self) -> None:
        buffer = io.BytesIO(_xlsx_bytes())
        with zipfile.ZipFile(buffer, "a") as archive:
            archive.writestr("xl/media/image1.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
            # Excel's printer settings: a DEVMODE, starting with a UTF-16 name.
            archive.writestr(
                "xl/printerSettings/printerSettings1.bin",
                "Microsoft Print".encode("utf-16-le") + b"\x00" * 64,
            )
        self.tool.set_files({"ledger": _sent_by_a_runtime(buffer.getvalue())})

        assert "first,OTTER" in self.tool._run(file_name="ledger")

    def test_forged_sheet_size_is_bounded_by_the_scan_budget(self) -> None:
        ledger = _forged_dimension_xlsx()
        assert len(ledger) < 10_000
        self.tool.set_files({"ledger": _sent_by_a_runtime(ledger)})

        result = self.tool._run(file_name="ledger")

        # The sheet holds two cells, far under the output budget, so only the
        # scan budget (charged per padded row) can have stopped the reading.
        assert "[Truncated: the workbook is too large to read in full]" in result
        assert "header" in result

    @pytest.mark.parametrize(
        ("part", "others"),
        [
            ("word/document.xml", ()),
            # The first part openpyxl reads, all at once.
            ("[Content_Types].xml", ("xl/workbook.xml",)),
        ],
    )
    def test_a_forged_member_size_doesnt_unpack_the_whole_member(
        self, part: str, others: tuple[str, ...]
    ) -> None:
        """Declared 1 KB with a matching CRC, holding 64 MB: read 1 KB at most."""
        data = _forged_size_package(part, others, real_mb=64, declared=1024)
        self.tool.set_files({"forged": _sent_by_a_runtime(data)})

        tracemalloc.start()
        try:
            result = self.tool._run(file_name="forged")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert result.startswith("Unable to read")
        assert peak < 16 * 1024 * 1024

    def test_a_package_larger_than_the_limit_unpacked_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(read_file_tool, "_MAX_EXTRACTED_BYTES", 1024)
        self.tool.set_files({"memo": _sent_by_a_runtime(_docx_bytes("x" * 4096))})

        assert "it is too large to read" in self.tool._run(file_name="memo")

    def test_a_member_compressed_another_way_is_refused(self) -> None:
        buffer = io.BytesIO(_docx_bytes("OTTER"))
        with zipfile.ZipFile(buffer, "a") as archive:
            archive.writestr("word/extra.xml", b"<x/>", zipfile.ZIP_BZIP2)
        self.tool.set_files({"memo": _sent_by_a_runtime(buffer.getvalue())})

        result = self.tool._run(file_name="memo")

        assert "unsupported compression method" in result
        assert "OTTER" not in result

    def test_a_shared_string_in_every_cell_is_bounded_by_the_text_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One shared string, used by every cell: each cell and the total capped."""
        monkeypatch.setattr(read_file_tool, "_MAX_TEXT_CHARS", 50_000)
        monkeypatch.setattr(read_file_tool, "_MAX_CELL_CHARS", 1_000)
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        for _ in range(200):
            sheet.append(["Z" * 5_000] * 10)
        buffer = io.BytesIO()
        workbook.save(buffer)
        self.tool.set_files({"ledger": _sent_by_a_runtime(buffer.getvalue())})

        result = self.tool._run(file_name="ledger")

        assert len(result) < 60_000
        assert "[Truncated: the workbook is too large to read in full]" in result
        assert "Z" * 1_000 + "…" in result
        assert "Z" * 1_001 not in result

    def test_a_wide_row_of_one_long_string_stops_copying_at_the_budget(
        self,
    ) -> None:
        """Cells are charged before they're copied, not after the whole row.

        Copying every cell first would hold 16,384 cut copies, about 1 GB.
        """
        row = ("Z" * 100_000,) * 16_384

        tracemalloc.start()
        try:
            values = read_file_tool._row_text(row, read_file_tool._MAX_TEXT_CHARS)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert values is None
        assert peak < 16 * 1024 * 1024

    def test_package_claiming_to_be_word_and_excel_stays_binary(self) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", "<x/>")
            archive.writestr("xl/workbook.xml", "<x/>")
        self.tool.set_files({"bundle": _sent_by_a_runtime(buffer.getvalue())})

        assert "Base64:" in self.tool._run(file_name="bundle")

    def test_excel_without_openpyxl_names_the_package(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workbook = _sent_by_a_runtime(_xlsx_bytes())
        monkeypatch.setitem(sys.modules, "openpyxl", None)
        self.tool.set_files({"ledger": workbook})

        assert "openpyxl" in self.tool._run(file_name="ledger")

    def test_other_zip_archives_stay_binary(self) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("notes.txt", "hello")
        self.tool.set_files({"bundle": _sent_by_a_runtime(buffer.getvalue())})

        assert "Base64:" in self.tool._run(file_name="bundle")


def test_read_xlsx_without_openpyxl_points_to_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "openpyxl", None)

    result = read_file_tool._read_xlsx_text(b"", "book.xlsx")

    assert "book.xlsx" in result
    assert "crewai[openpyxl]" in result
