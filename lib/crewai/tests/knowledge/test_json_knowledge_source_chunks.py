"""JSON knowledge chunks should hold file content, not the path-keyed dict repr."""

import json
from pathlib import Path
from unittest.mock import MagicMock

from crewai.knowledge.source.json_knowledge_source import JSONKnowledgeSource
from crewai.knowledge.storage.base_knowledge_storage import BaseKnowledgeStorage

JSON_DATA = {"Name": "Brandon", "City": "New York"}
EXPECTED_TEXT = "Name: Brandon\nCity: New York\n"


def test_add_chunks_only_json_content(tmp_path: Path) -> None:
    json_path = tmp_path / "person.json"
    json_path.write_text(json.dumps(JSON_DATA), encoding="utf-8")
    source = JSONKnowledgeSource(
        file_paths=[json_path], storage=MagicMock(spec=BaseKnowledgeStorage)
    )

    source.add()

    assert source.chunks == source._chunk_text(EXPECTED_TEXT)
