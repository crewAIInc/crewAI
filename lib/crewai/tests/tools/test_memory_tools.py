"""Tests for crewai.tools.memory_tools."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from crewai.tools.memory_tools import RememberTool


class _FakeMemory:
    read_only = False

    def __init__(self) -> None:
        self.remembered: list[str] = []
        self.remembered_many: list[list[str]] = []

    def remember(self, content: str) -> Any:
        self.remembered.append(content)
        return SimpleNamespace(scope="/test", importance=0.5)

    def remember_many(self, contents: list[str]) -> None:
        self.remembered_many.append(contents)


def test_remember_tool_empty_contents_saves_nothing() -> None:
    memory = _FakeMemory()
    tool = RememberTool(memory=memory, description="Save to memory")

    result = tool._run(contents=[])

    assert "Nothing was saved" in result
    assert memory.remembered == []
    assert memory.remembered_many == []


def test_remember_tool_single_content_still_saves() -> None:
    memory = _FakeMemory()
    tool = RememberTool(memory=memory, description="Save to memory")

    result = tool._run(contents=["the sky is blue"])

    assert "Saved to memory" in result
    assert memory.remembered == ["the sky is blue"]
