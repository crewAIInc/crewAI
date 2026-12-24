"""Encoding failures must not truncate an existing file."""

from pathlib import Path

import pytest
from crewai_tools.tools.file_writer_tool.file_writer_tool import FileWriterTool


@pytest.mark.parametrize(
    ("encoding", "content"),
    [("ascii", "café"), ("utf-8", "bad \ud800"), ("unknown-codec", "replacement")],
)
def test_encoding_error_preserves_existing_file(
    tmp_path: Path, encoding: str, content: str
) -> None:
    path = tmp_path / "notes.txt"
    path.write_bytes(b"original bytes")
    tool = FileWriterTool(base_dir=str(tmp_path), encoding=encoding)
    result = tool.run(filename="notes.txt", content=content, overwrite=True)
    assert "successfully" not in result
    assert path.read_bytes() == b"original bytes"


def test_valid_encoding_still_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("original", encoding="utf-8")
    tool = FileWriterTool(base_dir=str(tmp_path), encoding="utf-8")
    result = tool.run(filename="notes.txt", content="café", overwrite=True)
    assert "successfully" in result
    assert path.read_text(encoding="utf-8") == "café"
