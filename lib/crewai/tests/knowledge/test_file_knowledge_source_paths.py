from pathlib import Path
from types import SimpleNamespace

from crewai.knowledge.source.crew_docling_source import CrewDoclingSource
from crewai.knowledge.source.csv_knowledge_source import CSVKnowledgeSource
from crewai.knowledge.source.excel_knowledge_source import ExcelKnowledgeSource
from crewai.knowledge.source.text_file_knowledge_source import (
    TextFileKnowledgeSource,
)


def test_absolute_string_path_is_used_as_is(tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("absolute content", encoding="utf-8")

    source = TextFileKnowledgeSource(file_paths=str(notes))

    assert source.safe_file_paths == [notes]
    assert source.content == {notes: "absolute content"}


def test_absolute_string_path_csv(tmp_path: Path) -> None:
    data = tmp_path / "data.csv"
    data.write_text("name,value\nalpha,42\n", encoding="utf-8")

    source = CSVKnowledgeSource(file_paths=[str(data)])

    assert source.safe_file_paths == [data]
    assert "alpha 42" in source.content[data]


def test_relative_string_path_still_uses_knowledge_directory(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "notes.txt").write_text("relative content", encoding="utf-8")

    source = TextFileKnowledgeSource(file_paths="notes.txt")

    assert source.safe_file_paths == [Path("knowledge/notes.txt")]
    assert list(source.content.values()) == ["relative content"]


def test_docling_validate_content_absolute_string_path(tmp_path: Path) -> None:
    book = tmp_path / "book.pdf"
    book.write_bytes(b"%PDF-1.4")

    # validate_content only reads file_paths for local paths; calling it
    # unbound avoids requiring the optional docling dependency.
    fake = SimpleNamespace(file_paths=[str(book)])
    assert CrewDoclingSource.validate_content(fake) == [book]  # type: ignore[arg-type]


def test_docling_validate_content_relative_string_path(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "book.pdf").write_bytes(b"%PDF-1.4")

    fake = SimpleNamespace(file_paths=["book.pdf"])
    assert CrewDoclingSource.validate_content(fake) == [  # type: ignore[arg-type]
        Path("knowledge/book.pdf")
    ]


def test_excel_convert_to_path_absolute_string() -> None:
    convert = ExcelKnowledgeSource.convert_to_path
    assert convert(object(), "/tmp/book.xlsx") == Path("/tmp/book.xlsx")  # type: ignore[arg-type]
    assert convert(object(), "book.xlsx") == Path("knowledge/book.xlsx")  # type: ignore[arg-type]
