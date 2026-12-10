"""Unit tests for ReadFileTool."""

import base64
import io
from pathlib import Path
import re
import sys
import zipfile

from crewai.tools.agent_tools.read_file_tool import ReadFileTool
from crewai_files import File, ImageFile, PDFFile, TextFile
from crewai_files.core.sources import FileBytes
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
