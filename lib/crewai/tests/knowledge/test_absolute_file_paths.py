"""Absolute string paths must name the same knowledge files as Path objects."""

from pathlib import Path

import pytest
from crewai.knowledge.source.excel_knowledge_source import ExcelKnowledgeSource
from crewai.knowledge.source.text_file_knowledge_source import TextFileKnowledgeSource


@pytest.mark.parametrize("as_string", [False, True], ids=["path", "string"])
def test_text_source_accepts_absolute_path(tmp_path: Path, as_string: bool) -> None:
    path = tmp_path / "facts.txt"
    path.write_text("a useful fact", encoding="utf-8")
    source = TextFileKnowledgeSource(file_paths=[str(path) if as_string else path])
    assert source.content == {path: "a useful fact"}


@pytest.mark.parametrize("as_string", [False, True], ids=["path", "string"])
def test_excel_source_accepts_absolute_path(tmp_path: Path, as_string: bool) -> None:
    pd = pytest.importorskip("pandas")
    path = tmp_path / "facts.xlsx"
    pd.DataFrame({"fact": ["a useful fact"]}).to_excel(path, index=False)
    source = ExcelKnowledgeSource(file_paths=[str(path) if as_string else path])
    assert "a useful fact" in source.content[path]["Sheet1"]


def test_relative_string_still_uses_knowledge_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "knowledge"
    directory.mkdir()
    (directory / "facts.txt").write_text("relative fact", encoding="utf-8")
    source = TextFileKnowledgeSource(file_paths=["facts.txt"])
    assert list(source.content.values()) == ["relative fact"]
