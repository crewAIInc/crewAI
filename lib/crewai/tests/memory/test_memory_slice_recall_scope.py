"""Regression tests: MemorySlice.recall must apply its scope argument.

The requested scope is relative to each slice root, matching
MemoryScope.recall and the other MemorySlice path methods
(list_scopes / info / list_categories).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from crewai.memory.memory_scope import MemorySlice
from crewai.memory.types import MemoryMatch, MemoryRecord


def _slice_with_recording_memory(scopes: list[str]) -> tuple[MemorySlice, MagicMock]:
    memory = MagicMock()

    def fake_recall(query: str, scope: str | None = None, **kwargs: object) -> list:
        return [
            MemoryMatch(
                record=MemoryRecord(content=f"in {scope}", scope=scope or "/"),
                score=0.9,
            )
        ]

    memory.recall.side_effect = fake_recall
    return MemorySlice(memory=memory, scopes=scopes, read_only=True), memory


def _delegated_scopes(memory: MagicMock) -> list[str]:
    return [call.kwargs["scope"] for call in memory.recall.call_args_list]


@pytest.mark.parametrize("scope", ["/sub", "sub", "/sub/"])
def test_recall_narrows_every_slice_root(scope: str) -> None:
    view, memory = _slice_with_recording_memory(["/a", "/b"])

    matches = view.recall("q", scope=scope, depth="shallow")

    assert _delegated_scopes(memory) == ["/a/sub", "/b/sub"]
    assert [m.record.scope for m in matches] == ["/a/sub", "/b/sub"]


def test_recall_scope_under_root_slice() -> None:
    view, memory = _slice_with_recording_memory(["/", "/b"])

    view.recall("q", scope="/sub", depth="shallow")

    assert _delegated_scopes(memory) == ["/sub", "/b/sub"]


@pytest.mark.parametrize("scope", [None, "/"])
def test_recall_without_scope_searches_full_roots(scope: str | None) -> None:
    view, memory = _slice_with_recording_memory(["/a", "/b"])

    view.recall("q", scope=scope, depth="shallow")

    assert _delegated_scopes(memory) == ["/a", "/b"]
