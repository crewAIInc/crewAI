from __future__ import annotations

from unittest.mock import MagicMock

from crewai.memory.memory_scope import MemorySlice


def test_memory_slice_recall_narrows_each_scope() -> None:
    mem = MagicMock()
    mem.recall.return_value = []
    sl = MemorySlice(memory=mem, scopes=["/team/a", "/team/b"], read_only=True)

    sl.recall("query", scope="/private", limit=3, depth="shallow")

    assert [call.kwargs["scope"] for call in mem.recall.call_args_list] == [
        "/team/a/private",
        "/team/b/private",
    ]


def test_memory_slice_recall_defaults_to_slice_scopes() -> None:
    mem = MagicMock()
    mem.recall.return_value = []
    sl = MemorySlice(memory=mem, scopes=["/team/a", "/team/b"], read_only=True)

    sl.recall("query", limit=3, depth="shallow")

    assert [call.kwargs["scope"] for call in mem.recall.call_args_list] == [
        "/team/a",
        "/team/b",
    ]
