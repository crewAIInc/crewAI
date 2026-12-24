"""Tool for reading input files provided to the crew."""

from __future__ import annotations

import base64
import csv
from io import BytesIO, StringIO
from typing import TYPE_CHECKING
import zipfile
import zlib

from pydantic import BaseModel, Field, PrivateAttr

from crewai.tools.base_tool import BaseTool, _never_cache_function
from crewai.types.callback import SerializableCallable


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
# Office writes members stored or deflated; nothing else is unpacked.
_COMPRESSIONS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
# The text handed back for one document or workbook, and for one cell (Excel's
# own limit). A workbook's shared string can fill every cell it is used in, so
# counting cells alone doesn't bound the text.
_MAX_TEXT_CHARS = 2_000_000
_MAX_CELL_CHARS = 32_767
# A workbook's text is bounded twice, as in crewai-tools' URLReadTool: how many
# cells reach the model, and how many a hostile sheet can make openpyxl visit
# (it pads every row to the sheet's declared width, which a file can forge).
_XLSX_MAX_CELLS = 200_000
_XLSX_MAX_SCANNED_CELLS = 5_000_000
_XML_CHUNK_BYTES = 64 * 1024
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
    # A package claiming to be both hasn't been identified, so it stays binary.
    if _DOCX_PART in names and _XLSX_PART not in names:
        return "docx"
    if _XLSX_PART in names and _DOCX_PART not in names:
        return "xlsx"
    return None


class _DoctypeFoundError(Exception):
    pass


class _RootReachedError(Exception):
    pass


# How an XML document can begin, whatever its encoding (XML 1.0, appendix F):
# byte order marks, then "<" or "<?" in UTF-32 and UTF-16 without one, "<?xm"
# and its EBCDIC form. A part starting any other way is XML to no parser.
_XML_STARTS = (
    b"\x00\x00\xfe\xff",
    b"\xff\xfe\x00\x00",
    b"\x00\x00\xff\xfe",
    b"\xfe\xff\x00\x00",
    b"\xfe\xff",
    b"\xff\xfe",
    b"\xef\xbb\xbf",
    b"\x00\x00\x00<",
    b"<\x00\x00\x00",
    b"\x00\x00<\x00",
    b"\x00<\x00\x00",
    b"\x00<\x00?",
    b"<\x00?\x00",
    b"\x4c\x6f\xa7\x94",
)


def _could_be_xml(head: bytes) -> bool:
    """Whether some XML parser could read a part that begins with *head*."""
    return head.startswith(_XML_STARTS) or head.lstrip(b" \t\r\n").startswith(b"<")


class _PackageError(Exception):
    """A Word or Excel package that won't be read, and why."""


def _package_members(content: bytes) -> dict[str, bytes]:
    """Every member of a Word or Excel package, unpacked a chunk at a time.

    A member's declared size can be forged, and zipfile unpacks a whole member
    in one step when asked for all of it, so nothing here asks for all of it:
    the bytes are counted as they come out and reading stops at the limit.
    """
    members: dict[str, bytes] = {}
    total = 0
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if info.compress_type not in _COMPRESSIONS:
                    raise _PackageError("it uses an unsupported compression method")
                chunks: list[bytes] = []
                with archive.open(info) as member:
                    while chunk := member.read(_XML_CHUNK_BYTES):
                        total += len(chunk)
                        if total > _MAX_EXTRACTED_BYTES:
                            raise _PackageError("it is too large to read")
                        chunks.append(chunk)
                members[info.filename] = b"".join(chunks)
    except (zipfile.BadZipFile, RuntimeError, EOFError, zlib.error) as exc:
        raise _PackageError(f"it can't be unpacked ({exc})") from exc
    return members


def _repacked(members: dict[str, bytes]) -> bytes:
    """A stored archive of *members*, so its sizes are the ones just read."""
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _declares_dtd(data: bytes) -> bool:
    """Whether a package member is XML that declares a DTD.

    The XML parser itself looks, so the member's encoding (UTF-16, UTF-32)
    can't hide the declaration. A DTD can only come before the root element,
    so reading stops there. A member expat can't read counts as declaring one
    unless no XML parser could read it either (an image, say): another parser
    may take an encoding expat refuses, such as UTF-32, and the member's name
    doesn't decide which parts a reader opens.
    """
    from xml.parsers import expat

    parser = expat.ParserCreate()

    def doctype(*_: object) -> None:
        raise _DoctypeFoundError

    def root(*_: object) -> None:
        raise _RootReachedError

    parser.StartDoctypeDeclHandler = doctype
    parser.StartElementHandler = root
    try:
        for start in range(0, len(data), _XML_CHUNK_BYTES):
            parser.Parse(data[start : start + _XML_CHUNK_BYTES], False)
        parser.Parse(b"", True)
    except _DoctypeFoundError:
        return True
    except _RootReachedError:
        return False
    except expat.ExpatError:
        return _could_be_xml(data[:64])
    return False


def _checked_package(content: bytes) -> dict[str, bytes]:
    """The members of a Word or Excel package that is safe to parse.

    Refusing a DTD is what stops entity expansion: an expanded entity can grow
    a part far past its size in the archive, which no size check bounds.
    """
    members = _package_members(content)
    if any(_declares_dtd(data) for data in members.values()):
        raise _PackageError("it declares a DTD")
    return members


def _read_docx_text(content: bytes, filename: str) -> str:
    """Text of a Word document, one paragraph per line.

    Read with the standard library: the body is XML inside the archive. A
    document that declares a DTD is refused rather than parsed, so no entity
    can be expanded.
    """
    from xml.etree import ElementTree

    try:
        xml = _checked_package(content).get(_DOCX_PART)
    except _PackageError as exc:
        return f"Unable to read Word document '{filename}': {exc}"
    if xml is None:
        return f"Unable to read Word document '{filename}'"
    try:
        # Safe here: a DTD, the only route to entity expansion, is refused above
        # by the parser itself, and ElementTree never fetches external resources.
        root = ElementTree.fromstring(xml)  # noqa: S314
    except ElementTree.ParseError as exc:
        return f"Unable to read Word document '{filename}': {exc}"

    # One walk in document order, each node once: a paragraph nested inside
    # another (a text box, say) isn't read again for every paragraph around
    # it, and the text stops at the budget rather than being cut afterwards.
    parts: list[str] = []
    remaining = _MAX_TEXT_CHARS
    truncated = False
    started = False
    for node in root.iter():
        if node.tag == f"{_WORD_NS}p":
            piece = "\n" if started else ""
            started = True
        elif node.tag == f"{_WORD_NS}t":
            piece = node.text or ""
        elif node.tag == f"{_WORD_NS}tab":
            piece = "\t"
        elif node.tag in (f"{_WORD_NS}br", f"{_WORD_NS}cr"):
            piece = "\n"
        else:
            continue
        if len(piece) > remaining:
            parts.append(piece[:remaining])
            truncated = True
            break
        parts.append(piece)
        remaining -= len(piece)
    text = "".join(parts).strip()
    if truncated:
        return text + "\n\n[Truncated: the document is too large to read in full]"
    return text or f"[Word document with no text: {filename}]"


def _row_text(row: tuple[object, ...], writable: int) -> list[str] | None:
    """A row's cells as text, or None when they would pass *writable* chars.

    Each cell is charged before it is copied: one shared string can fill every
    cell of a row, and copying the row first would hold all those copies.
    """
    values: list[str] = []
    size = 0
    for value in row:
        text = "" if value is None else str(value)
        size += min(len(text), _MAX_CELL_CHARS)
        if size > writable:
            return None
        if len(text) > _MAX_CELL_CHARS:
            text = text[:_MAX_CELL_CHARS] + "…"
        values.append(text)
    return values


def _read_xlsx_text(content: bytes, filename: str) -> str:
    """Each sheet of an Excel workbook as comma-separated rows."""
    try:
        from openpyxl import load_workbook  # type: ignore[import-untyped]
    except ImportError:
        return (
            f"[Excel workbook: {filename}] Reading it needs the openpyxl package "
            "(pip install 'crewai[openpyxl]')."
        )

    try:
        # openpyxl parses with ElementTree unless lxml is installed, and
        # ElementTree expands a DTD's entities. It is handed the members just
        # read, repacked, so no size it reads can be forged either.
        package = _repacked(_checked_package(content))
        workbook = load_workbook(BytesIO(package), read_only=True, data_only=True)
    except Exception as exc:
        return f"Unable to read Excel workbook '{filename}': {exc}"

    sheets: list[str] = []
    scannable = _XLSX_MAX_SCANNED_CELLS
    emittable = _XLSX_MAX_CELLS
    writable = _MAX_TEXT_CHARS
    truncated = False
    try:
        for sheet in workbook.worksheets:
            out = StringIO()
            writer = csv.writer(out, lineterminator="\n")
            for row in sheet.iter_rows(values_only=True):
                # Charged before the row is touched: a blank row padded to a
                # forged width costs as much to skip as to read.
                if len(row) > scannable:
                    truncated = True
                    break
                scannable -= len(row)
                values = _row_text(row, writable)
                if values is not None and not any(values):
                    continue
                size = 0 if values is None else sum(map(len, values)) + len(values)
                if values is None or len(values) > emittable or size > writable:
                    truncated = True
                    break
                emittable -= len(values)
                writable -= size
                writer.writerow(values)
            rows = out.getvalue().rstrip("\n")
            sheets.append(f"Sheet: {sheet.title}\n{rows}")
            if truncated:
                break
    except Exception as exc:
        # In read-only mode a sheet is parsed only as its rows are read.
        return f"Unable to read Excel workbook '{filename}': {exc}"
    finally:
        workbook.close()
    text = "\n\n".join(sheets) or f"[Excel workbook with no sheets: {filename}]"
    if truncated:
        text += "\n\n[Truncated: the workbook is too large to read in full]"
    return text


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
    # Never cached: a cached answer is keyed by the file's name, and another
    # kickoff's file can have the same name (a runtime names them document_1).
    cache_function: SerializableCallable = Field(default=_never_cache_function)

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

        # A declared text type can still hold non-UTF-8 bytes (e.g. a
        # Latin-1 notes.txt), and text whose type was given as something
        # else (e.g. application/csv, or application/octet-stream for a
        # file named without an extension) can still be text. One
        # _as_text check covers both: bytes that are not valid UTF-8, or
        # that contain NULs, fall through to the base64 result instead of
        # raising UnicodeDecodeError out of the tool call.
        if any(content_type.startswith(t) for t in text_types) or not (
            content_type.startswith(_NOT_TEXT_PREFIXES)
        ):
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
