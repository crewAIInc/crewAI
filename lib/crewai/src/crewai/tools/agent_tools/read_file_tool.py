"""Tool for reading input files provided to the crew."""

from __future__ import annotations

import base64
import csv
from io import BytesIO, StringIO
from typing import TYPE_CHECKING
import zipfile

from pydantic import BaseModel, Field, PrivateAttr

from crewai.tools.base_tool import BaseTool


if TYPE_CHECKING:
    from crewai_files import FileInput


# A Word or Excel file is a zip archive; these mark which one it is, whatever
# content type its name or bytes were given (often application/zip or
# application/octet-stream for a file named without an extension).
_DOCX_PART = "word/document.xml"
_XLSX_PART = "xl/workbook.xml"
# Text is read out of an archive only up to this size, so a small file that
# expands enormously can't exhaust memory.
_MAX_EXTRACTED_BYTES = 50 * 1024 * 1024
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_NOT_TEXT_PREFIXES = ("image/", "audio/", "video/")


def _office_kind(content: bytes) -> str | None:
    """Return "docx" or "xlsx" for a Word or Excel file, else None."""
    if not content.startswith(b"PK\x03\x04"):
        return None
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile:
        return None
    if _DOCX_PART in names:
        return "docx"
    if _XLSX_PART in names:
        return "xlsx"
    return None


def _read_docx_text(content: bytes, filename: str) -> str:
    """Text of a Word document, one paragraph per line.

    Read with the standard library: the body is XML inside the archive. A
    document that declares a DTD is refused rather than parsed, so no entity
    can be expanded.
    """
    from xml.etree import ElementTree

    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            info = archive.getinfo(_DOCX_PART)
            if info.file_size > _MAX_EXTRACTED_BYTES:
                return f"[Word document too large to read: {filename}]"
            xml = archive.read(info)
    except (zipfile.BadZipFile, KeyError):
        return f"Unable to read Word document '{filename}'"
    if b"<!DOCTYPE" in xml:
        return f"Unable to read Word document '{filename}': it declares a DTD"
    try:
        # Safe here: a DTD, the only route to entity expansion, is refused above,
        # and ElementTree never fetches external resources.
        root = ElementTree.fromstring(xml)  # noqa: S314
    except ElementTree.ParseError as exc:
        return f"Unable to read Word document '{filename}': {exc}"

    paragraphs: list[str] = []
    for paragraph in root.iter(f"{_WORD_NS}p"):
        parts: list[str] = []
        for node in paragraph.iter():
            if node.tag == f"{_WORD_NS}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{_WORD_NS}tab":
                parts.append("\t")
            elif node.tag in (f"{_WORD_NS}br", f"{_WORD_NS}cr"):
                parts.append("\n")
        paragraphs.append("".join(parts))
    text = "\n".join(paragraphs).strip()
    return text or f"[Word document with no text: {filename}]"


def _read_xlsx_text(content: bytes, filename: str) -> str:
    """Each sheet of an Excel workbook as comma-separated rows."""
    try:
        from openpyxl import load_workbook  # type: ignore[import-untyped]
    except ImportError:
        return (
            f"[Excel workbook: {filename}] Reading it needs the openpyxl package "
            "(pip install openpyxl)."
        )

    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            extracted = sum(info.file_size for info in archive.infolist())
        if extracted > _MAX_EXTRACTED_BYTES:
            return f"[Excel workbook too large to read: {filename}]"
        workbook = load_workbook(BytesIO(content), read_only=True, data_only=True)
    except Exception as exc:
        return f"Unable to read Excel workbook '{filename}': {exc}"

    sheets: list[str] = []
    try:
        for sheet in workbook.worksheets:
            out = StringIO()
            writer = csv.writer(out, lineterminator="\n")
            for row in sheet.iter_rows(values_only=True):
                writer.writerow("" if value is None else value for value in row)
            sheets.append(f"Sheet: {sheet.title}\n{out.getvalue().rstrip()}")
    finally:
        workbook.close()
    return "\n\n".join(sheets) or f"[Excel workbook with no sheets: {filename}]"


def _as_text(content: bytes) -> str | None:
    """The content as text when it is UTF-8 with no NUL bytes, else None."""
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return None if "\x00" in text else text


class ReadFileToolSchema(BaseModel):
    """Schema for read file tool arguments."""

    file_name: str = Field(..., description="The name of the input file to read")


class ReadFileTool(BaseTool):
    """Tool for reading input files provided to the crew kickoff.

    Provides agents access to files passed via the `files` key in inputs.
    """

    name: str = "read_file"
    description: str = (
        "Read content from an input file by name. Returns text for text, CSV, "
        "PDF, Word (.docx) and Excel (.xlsx) files, or base64 for other binary files."
    )
    args_schema: type[BaseModel] = ReadFileToolSchema

    _files: dict[str, FileInput] | None = PrivateAttr(default=None)

    def set_files(self, files: dict[str, FileInput] | None) -> None:
        """Set available input files.

        Args:
            files: Dictionary mapping file names to file inputs.
        """
        self._files = files

    def _run(self, file_name: str, **kwargs: object) -> str:
        """Read an input file by name.

        Args:
            file_name: The name of the file to read.

        Returns:
            File content as text for text files, or base64 encoded for binary.
        """
        if not self._files:
            return "No input files available."

        if file_name not in self._files:
            available = ", ".join(self._files.keys())
            return f"File '{file_name}' not found. Available files: {available}"

        file_input = self._files[file_name]
        content = file_input.read()
        content_type = file_input.content_type
        filename = file_input.filename or file_name

        if content_type == "application/pdf":
            return self._read_pdf_text(content, filename)

        office = _office_kind(content)
        if office == "docx":
            return _read_docx_text(content, filename)
        if office == "xlsx":
            return _read_xlsx_text(content, filename)

        text_types = (
            "text/",
            "application/json",
            "application/xml",
            "application/x-yaml",
        )

        if any(content_type.startswith(t) for t in text_types):
            return content.decode("utf-8")

        # Text whose type was given as something else, e.g. application/csv or
        # application/octet-stream for a file named without an extension.
        if not content_type.startswith(_NOT_TEXT_PREFIXES):
            text = _as_text(content)
            if text is not None:
                return text

        encoded = base64.b64encode(content).decode("ascii")
        return f"[Binary file: {filename} ({content_type})]\nBase64: {encoded}"

    def _read_pdf_text(self, content: bytes, filename: str) -> str:
        """Extract text from a PDF instead of returning base64."""
        try:
            from pypdf import PdfReader
        except ImportError:
            encoded = base64.b64encode(content).decode("ascii")
            return f"[Binary file: {filename} (application/pdf)]\nBase64: {encoded}"

        try:
            reader = PdfReader(BytesIO(content))
            page_text = [text for page in reader.pages if (text := page.extract_text())]
        except Exception as exc:
            return f"Unable to extract text from PDF '{filename}': {exc}"

        if not page_text:
            return f"[PDF file with no extractable text: {filename}]"

        return "\n\n".join(page_text)
