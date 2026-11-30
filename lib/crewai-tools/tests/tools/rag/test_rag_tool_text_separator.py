"""Plain text containing path separators must not be rewritten as a file path."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from crewai_tools.adapters.crewai_rag_adapter import CrewAIRagAdapter
from crewai_tools.tools.rag.rag_tool import RagTool


@pytest.fixture()
def tool() -> RagTool:
    mock_client = MagicMock()
    mock_client.get_or_create_collection = MagicMock(return_value=None)
    mock_client.add_documents = MagicMock(return_value=None)
    mock_client.search = MagicMock(return_value=[])
    with (
        patch(
            "crewai_tools.adapters.crewai_rag_adapter.get_rag_client",
            return_value=mock_client,
        ),
        patch(
            "crewai_tools.adapters.crewai_rag_adapter.create_client",
            return_value=mock_client,
        ),
    ):
        return RagTool()


def test_text_with_slash_is_passed_unchanged(tool: RagTool) -> None:
    with patch.object(CrewAIRagAdapter, "add") as add:
        tool.add("Ratio is 3/4 of the total", data_type="text")

    args, _ = add.call_args
    assert args == ("Ratio is 3/4 of the total",)


def test_existing_file_path_is_still_resolved(
    tool: RagTool, tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    notes = tmp_path / "sub" / "notes.txt"
    notes.write_text("hello", encoding="utf-8")

    with patch.object(CrewAIRagAdapter, "add") as add:
        tool.add("sub/notes.txt", data_type="text_file")

    args, _ = add.call_args
    assert args == (str(notes.resolve()),)
