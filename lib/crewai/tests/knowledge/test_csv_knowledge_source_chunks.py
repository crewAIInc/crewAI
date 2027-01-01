"""CSV knowledge chunks should hold file content, not the path-keyed dict repr."""

from pathlib import Path
from unittest.mock import MagicMock

from crewai.knowledge.source.csv_knowledge_source import CSVKnowledgeSource
from crewai.knowledge.storage.base_knowledge_storage import BaseKnowledgeStorage


CSV_TEXT = "Name,Age\nBrandon,30\nAlice,25\n"
EXPECTED_TEXT = "Name Age\nBrandon 30\nAlice 25\n"


def test_add_chunks_only_csv_content(tmp_path: Path) -> None:
    csv_path = tmp_path / "people.csv"
    csv_path.write_text(CSV_TEXT, encoding="utf-8")
    source = CSVKnowledgeSource(
        file_paths=[csv_path], storage=MagicMock(spec=BaseKnowledgeStorage)
    )

    source.add()

    assert source.chunks == source._chunk_text(EXPECTED_TEXT)
