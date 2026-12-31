"""Regression tests for file knowledge sources handling UTF-8 BOMs."""

from __future__ import annotations

from pathlib import Path

from crewai.knowledge.source.csv_knowledge_source import CSVKnowledgeSource
from crewai.knowledge.source.json_knowledge_source import JSONKnowledgeSource
from crewai.knowledge.source.text_file_knowledge_source import (
    TextFileKnowledgeSource,
)

BOM = b"\xef\xbb\xbf"


def test_json_knowledge_source_loads_bom_prefixed_file(tmp_path: Path):
    path = tmp_path / "data.json"
    path.write_bytes(BOM + b'{"name": "crew"}')

    source = JSONKnowledgeSource(file_paths=[path])

    assert "crew" in next(iter(source.content.values()))


def test_csv_knowledge_source_strips_bom_and_preserves_quoted_crlf(tmp_path: Path):
    path = tmp_path / "data.csv"
    path.write_bytes(BOM + b'name,city\r\n"Ann\r\nLee",Paris\r\n')

    source = CSVKnowledgeSource(file_paths=[path])
    content = next(iter(source.content.values()))

    assert "\ufeff" not in content
    assert content.startswith("name city")
    assert "Ann\r\nLee" in content


def test_text_knowledge_source_strips_bom(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_bytes(BOM + b"hello knowledge")

    source = TextFileKnowledgeSource(file_paths=[path])

    assert next(iter(source.content.values())) == "hello knowledge"
