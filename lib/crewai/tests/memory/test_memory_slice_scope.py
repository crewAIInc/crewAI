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


def test_memory_slice_recall_root_scope_stays_default() -> None:
    mem = MagicMock()
    mem.recall.return_value = []
    sl = MemorySlice(memory=mem, scopes=["/team/a", "/"], read_only=True)

    sl.recall("query", scope="/", limit=3, depth="shallow")

    assert [call.kwargs["scope"] for call in mem.recall.call_args_list] == [
        "/team/a",
        "/",
    ]


def test_memory_slice_list_scopes_normalizes_joined_paths() -> None:
    mem = MagicMock()
    mem.list_scopes.return_value = []
    sl = MemorySlice(memory=mem, scopes=["/team/a", "/"], read_only=True)

    sl.list_scopes("private")

    assert [call.args[0] for call in mem.list_scopes.call_args_list] == [
        "/team/a/private",
        "/private",
    ]


def test_memory_slice_info_and_categories_use_joined_paths() -> None:
    mem = MagicMock()
    info = mem.info.return_value
    info.record_count = 0
    info.categories = []
    info.oldest_record = None
    info.newest_record = None
    info.child_scopes = []
    mem.list_categories.return_value = {}
    sl = MemorySlice(memory=mem, scopes=["/team/a", "/"], read_only=True)

    sl.info("private")
    sl.list_categories("private")

    assert [call.args[0] for call in mem.info.call_args_list] == [
        "/team/a/private",
        "/private",
    ]
    assert [call.args[0] for call in mem.list_categories.call_args_list] == [
        "/team/a/private",
        "/private",
    ]


def test_memory_slice_remember_uses_explicit_scope() -> None:
    mem = MagicMock()
    sl = MemorySlice(
        memory=mem, scopes=["/team/a", "/team/b"], read_only=False
    )

    sl.remember("fact", scope="/team/a/notes")

    assert mem.remember.call_args.kwargs["scope"] == "/team/a/notes"
