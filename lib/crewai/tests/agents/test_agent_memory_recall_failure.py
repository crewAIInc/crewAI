"""A failed memory recall degrades to no memory, but must not do so silently."""

from __future__ import annotations

import logging
from typing import Any

from crewai.agent import Agent
from crewai.task import Task


class _BrokenMemory:
    """Unified memory whose embedding provider has gone away."""

    read_only = False
    root_scope = None

    def drain_writes(self) -> None:
        pass

    def recall(self, *_args: Any, **_kwargs: Any):
        raise ConnectionError("embedding provider unreachable")


def test_a_failed_memory_recall_is_logged_as_a_warning(caplog):
    agent = Agent(role="Narrator", goal="Narrate", backstory="A game master.")
    agent.memory = _BrokenMemory()
    task = Task(description="Say something", expected_output="A line.", agent=agent)

    with caplog.at_level(logging.WARNING, logger="crewai.agent.core"):
        prompt = agent._retrieve_memory_context(task, "the prompt")

    assert prompt == "the prompt"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "Memory recall failed for agent 'Narrator'" in message
    assert "ConnectionError: embedding provider unreachable" in message
    assert "continuing without memory" in message


def test_a_successful_memory_recall_logs_no_warning(caplog):
    class _EmptyMemory(_BrokenMemory):
        def recall(self, *_args: Any, **_kwargs: Any):
            return []

    agent = Agent(role="Narrator", goal="Narrate", backstory="A game master.")
    agent.memory = _EmptyMemory()
    task = Task(description="Say something", expected_output="A line.", agent=agent)

    with caplog.at_level(logging.WARNING, logger="crewai.agent.core"):
        assert agent._retrieve_memory_context(task, "the prompt") == "the prompt"

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
