from pathlib import Path

from crewai.knowledge.source.text_file_knowledge_source import (
    TextFileKnowledgeSource,
)
from crewai.knowledge.source.utils.source_helper import SourceHelper
import pytest


@pytest.fixture
def knowledge_notes(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    notes = knowledge / "notes.txt"
    notes.write_text("helper content", encoding="utf-8")
    return notes


def test_get_source_with_default_metadata(knowledge_notes: Path) -> None:
    source = SourceHelper.get_source("notes.txt")

    assert isinstance(source, TextFileKnowledgeSource)
    assert source.metadata == {}
    assert list(source.content.values()) == ["helper content"]


def test_get_source_forwards_metadata(knowledge_notes: Path) -> None:
    source = SourceHelper.get_source("notes.txt", metadata={"origin": "test"})

    assert source.metadata == {"origin": "test"}


def test_get_source_rejects_unsupported_type() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        SourceHelper.get_source("notes.md")
