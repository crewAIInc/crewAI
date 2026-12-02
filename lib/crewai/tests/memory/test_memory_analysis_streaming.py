"""Memory's internal LLM must not stream, even under a turn-wide streaming default."""

from __future__ import annotations

from typing import Any, ClassVar

from crewai.llms.base_llm import BaseLLM, call_stream_override, turn_stream_default
from crewai.memory.unified_memory import Memory, _non_streaming_analysis_llm


class RecordingLLM(BaseLLM):
    modes: ClassVar[list[bool | None]] = []

    def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
        self.modes.append(self._effective_stream())
        return "ok"


def test_analysis_llm_does_not_stream_under_turn_default() -> None:
    RecordingLLM.modes = []
    llm = RecordingLLM(model="gpt-4o-mini", stream=True)
    analysis_llm = _non_streaming_analysis_llm(llm)

    with turn_stream_default(True):
        analysis_llm.call("hi")

    assert RecordingLLM.modes == [False]


def test_analysis_llm_is_a_copy_so_the_agent_llm_still_streams() -> None:
    RecordingLLM.modes = []
    llm = RecordingLLM(model="gpt-4o-mini")
    _non_streaming_analysis_llm(llm)

    with turn_stream_default(True):
        llm.call("hi")

    assert RecordingLLM.modes == [True]


def test_explicit_call_override_still_wins_over_internal_mark() -> None:
    RecordingLLM.modes = []
    analysis_llm = _non_streaming_analysis_llm(RecordingLLM(model="gpt-4o-mini"))

    with call_stream_override(analysis_llm, True):
        analysis_llm.call("hi")

    assert RecordingLLM.modes == [True]


def test_memory_llm_does_not_stream_under_turn_default() -> None:
    RecordingLLM.modes = []
    memory = Memory(llm=RecordingLLM(model="gpt-4o-mini"))

    with turn_stream_default(True):
        memory._llm.call("hi")

    assert RecordingLLM.modes == [False]


def test_lazily_built_memory_llm_does_not_stream_under_turn_default(
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    memory = Memory(llm="gpt-4o-mini")

    with turn_stream_default(True):
        assert memory._llm._effective_stream() is False
