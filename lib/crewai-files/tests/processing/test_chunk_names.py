"""Caller keys and all generated file chunks must survive batch processing."""

from io import BytesIO

from crewai_files import FileBytes, PDFFile, TextFile
from crewai_files.processing.constraints import PDFConstraints, ProviderConstraints
from crewai_files.processing.processor import FileProcessor
from pypdf import PdfReader, PdfWriter
import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("chunked_first", [False, True])
async def test_chunk_names_do_not_overwrite_other_inputs(
    chunked_first: bool, use_async: bool
) -> None:
    writer = PdfWriter()
    for width in (200, 300):
        writer.add_blank_page(width=width, height=100)
    stream = BytesIO()
    writer.write(stream)
    pdf = PDFFile(
        source=FileBytes(data=stream.getvalue(), filename="doc.pdf"), mode="chunk"
    )
    note = TextFile(source=FileBytes(data=b"note", filename="note.txt"))
    files = {"doc": pdf, "doc_chunk_0": note, "doc_chunk_0_1": note}
    if not chunked_first:
        files = dict(reversed(files.items()))
    processor = FileProcessor(
        ProviderConstraints(
            name="anthropic", pdf=PDFConstraints(max_size_bytes=100000, max_pages=1)
        )
    )

    if use_async:
        result = await processor.aprocess_files(files)
    else:
        result = processor.process_files(files)

    assert len(result) == 4
    assert result["doc_chunk_0"] is note
    assert result["doc_chunk_0_1"] is note
    assert isinstance(result["doc_chunk_1"], PDFFile)
    assert [
        PdfReader(BytesIO(item.read())).pages[0].mediabox.width
        for item in result.values()
        if isinstance(item, PDFFile)
    ] == [200, 300]
