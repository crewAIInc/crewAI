"""Regression tests for the scope of memories used in HITL pre-review."""

from types import SimpleNamespace
from typing import Any

from crewai.flow.human_feedback import _pre_review_with_lessons
from crewai.memory.types import MemoryMatch, MemoryRecord


class _FakeMemory:
    def __init__(self, matches: list[MemoryMatch]) -> None:
        self._matches = matches
        self.calls: list[tuple[str, str | None]] = []

    def recall(self, query: str, source: str | None = None) -> list[MemoryMatch]:
        self.calls.append((query, source))
        return self._matches


class _RecordingLLM:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] | None = None

    def supports_function_calling(self) -> bool:
        return False

    def call(self, messages: list[dict[str, Any]]) -> str:
        self.messages = messages
        return "reviewed output"


def _match(content: str, source: str | None) -> MemoryMatch:
    return MemoryMatch(
        record=MemoryRecord(content=content, source=source),
        score=0.9,
    )


def test_memories_from_another_source_are_not_used_as_lessons() -> None:
    llm = _RecordingLLM()
    memory = _FakeMemory([_match("an unrelated fact", source="some_other_agent")])
    flow = SimpleNamespace(memory=memory)

    result = _pre_review_with_lessons(
        flow,
        "draft",
        "original output",
        llm=llm,
        learn_source="hitl",
        learn_strict=False,
    )

    assert result == "original output"
    assert llm.messages is None


def test_lessons_from_the_configured_source_are_used() -> None:
    llm = _RecordingLLM()
    memory = _FakeMemory([_match("Use active voice", source="hitl")])
    flow = SimpleNamespace(memory=memory)

    result = _pre_review_with_lessons(
        flow,
        "draft",
        "original output",
        llm=llm,
        learn_source="hitl",
        learn_strict=False,
    )

    assert result == "reviewed output"
    assert llm.messages is not None
    assert "Use active voice" in llm.messages[-1]["content"]
