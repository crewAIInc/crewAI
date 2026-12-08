"""Agent.kickoff() saves to memory only when the memory accepts writes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from crewai import Agent
from crewai.llms.base_llm import BaseLLM
from crewai.memory.unified_memory import Memory


class _AnswerLLM(BaseLLM):
    """Offline LLM that answers immediately."""

    def __init__(self) -> None:
        super().__init__(model="answer-model")

    def call(
        self,
        messages,
        tools=None,
        callbacks=None,
        available_functions=None,
        from_task=None,
        from_agent=None,
        response_model=None,
    ) -> str:
        return "Thought: I know the answer.\nFinal Answer: the answer"

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 4096


@pytest.fixture
def memory(tmp_path: Path) -> Memory:
    embedder = MagicMock(side_effect=lambda texts: [[0.1] * 8 for _ in texts])
    return Memory(storage=str(tmp_path / "mem"), llm=MagicMock(), embedder=embedder)


def _kickoff(agent_memory) -> list[tuple[str, str]]:
    agent = Agent(
        role="Researcher",
        goal="Answer questions.",
        backstory="Test agent.",
        llm=_AnswerLLM(),
        memory=agent_memory,
    )
    logged: list[tuple[str, str]] = []
    with patch.object(
        type(agent._logger),
        "log",
        lambda _self, level, message, *args, **kwargs: logged.append((level, message)),
    ):
        result = agent.kickoff("What is the policy?")
    assert result.raw == "the answer"
    return logged


def test_kickoff_does_not_extract_into_read_only_memory(memory: Memory) -> None:
    memory.read_only = True
    with patch.object(Memory, "extract_memories", return_value=["a fact"]) as extract:
        _kickoff(memory)

    extract.assert_not_called()
    assert memory.list_records() == []


def test_kickoff_does_not_extract_into_read_only_slice(memory: Memory) -> None:
    view = memory.slice(scopes=["/agent/researcher"], read_only=True)
    with patch.object(Memory, "extract_memories", return_value=["a fact"]) as extract:
        logged = _kickoff(view)

    extract.assert_not_called()
    assert [m for level, m in logged if level == "error"] == []
    assert memory.list_records() == []


def test_kickoff_still_saves_to_writable_memory(memory: Memory) -> None:
    with patch.object(Memory, "extract_memories", return_value=["a fact"]) as extract:
        _kickoff(memory)
    memory.drain_writes()

    extract.assert_called_once()
    assert [r.content for r in memory.list_records()] == ["a fact"]
