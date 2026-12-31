"""CSV/JSON knowledge sources must chunk file content, not str(dict) repr."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from crewai.knowledge.source.csv_knowledge_source import CSVKnowledgeSource
from crewai.knowledge.source.json_knowledge_source import JSONKnowledgeSource


def test_csv_source_chunks_content_not_dict_repr(tmp_path: Path) -> None:
    csv_path = tmp_path / "secret-salaries.csv"
    csv_path.write_text("Name,Salary\nAlice,100\n", encoding="utf-8")

    source = CSVKnowledgeSource(file_paths=[csv_path])
    source.storage = MagicMock()
    source.add()

    joined = "\n".join(source.chunks)
    assert "Alice 100" in joined
    assert "PosixPath" not in joined
    assert str(csv_path) not in joined
    assert "\\n" not in joined


def test_json_source_chunks_content_not_dict_repr(tmp_path: Path) -> None:
    json_path = tmp_path / "people.json"
    json_path.write_text(
        json.dumps({"people": [{"name": "Alice", "city": "NYC"}]}),
        encoding="utf-8",
    )

    source = JSONKnowledgeSource(file_paths=[json_path])
    source.storage = MagicMock()
    source.add()

    joined = "\n".join(source.chunks)
    assert "Alice" in joined
    assert "PosixPath" not in joined
    assert str(json_path) not in joined
    assert "\\n" not in joined
