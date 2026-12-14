"""Regression tests for Agent.max_execution_time wall-clock enforcement."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from crewai import Agent, Task
from crewai.agents.agent_executor import AgentExecutor
from crewai.lite_agent_output import LiteAgentOutput
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool


def test_timeout_is_raised_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """The timeout error must not wait for the runaway worker to finish."""
    release = threading.Event()

    def slow_execution(self: Agent, **kwargs: object) -> str:
        release.wait(2)
        return "done"

    monkeypatch.setattr(Agent, "_execute_without_timeout", slow_execution)
    agent = Agent(role="Researcher", goal="Test", backstory="Test")
    task = Task(description="slow task", expected_output="done")

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        agent._execute_with_timeout("prompt", task, 0.05)
    elapsed = time.monotonic() - started
    release.set()

    assert elapsed < 1.5


def test_agent_kickoff_enforces_max_execution_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent.kickoff must raise TimeoutError when max_execution_time is exceeded."""
    release = threading.Event()

    def slow_execute(self: Agent, *args: object, **kwargs: object) -> object:
        release.wait(2)
        return LiteAgentOutput(raw="done", agent_role="Researcher")

    monkeypatch.setattr(Agent, "_execute_and_build_output", slow_execute)
    agent = Agent(
        role="Researcher", goal="Test", backstory="Test", max_execution_time=1
    )

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="execution timed out after 1 seconds"):
        agent.kickoff("hello")
    elapsed = time.monotonic() - started
    release.set()

    assert elapsed < 1.5


@pytest.mark.asyncio
async def test_agent_kickoff_async_enforces_max_execution_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent.kickoff_async must raise TimeoutError when max_execution_time is exceeded."""

    async def slow_execute_async(
        self: Agent, *args: object, **kwargs: object
    ) -> object:
        await asyncio.sleep(2)
        return LiteAgentOutput(raw="done", agent_role="Researcher")

    monkeypatch.setattr(Agent, "_execute_and_build_output_async", slow_execute_async)
    agent = Agent(
        role="Researcher", goal="Test", backstory="Test", max_execution_time=1
    )

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="execution timed out after 1 seconds"):
        await agent.kickoff_async("hello")
    elapsed = time.monotonic() - started

    assert elapsed < 1.5


def test_agent_kickoff_stops_further_calls_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After TimeoutError, the worker thread must not start more LLM or tool calls."""
    release = threading.Event()
    invoke_done = threading.Event()
    tool_calls = 0

    class _SlowTool(BaseTool):
        name: str = "slow_tool"
        description: str = "A tool that should not run after timeout."

        def _run(self, **kwargs: Any) -> str:
            nonlocal tool_calls
            tool_calls += 1
            return "tool output"

    class _DelayedActionLLM(BaseLLM):
        def __init__(self) -> None:
            super().__init__(model="delayed")
            object.__setattr__(self, "calls", 0)

        def call(self, messages: Any, **kwargs: Any) -> str:
            self.calls += 1
            release.wait(2)
            return "Thought: need tool\nAction: slow_tool\nAction Input: {}"

        async def acall(self, messages: Any, **kwargs: Any) -> str:
            return self.call(messages, **kwargs)

        def supports_function_calling(self) -> bool:
            return False

        def supports_stop_words(self) -> bool:
            return False

        def get_context_window_size(self) -> int:
            return 8192

    orig_invoke = AgentExecutor.invoke

    def tracked_invoke(
        self: AgentExecutor, inputs: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            result = orig_invoke(self, inputs)
            assert isinstance(result, dict)
            return result
        finally:
            invoke_done.set()

    monkeypatch.setattr(AgentExecutor, "invoke", tracked_invoke)

    llm = _DelayedActionLLM()
    agent = Agent(
        role="Researcher",
        goal="Test",
        backstory="Test",
        llm=llm,
        tools=[_SlowTool()],
        max_execution_time=1,
    )

    with pytest.raises(TimeoutError, match="execution timed out after 1 seconds"):
        agent.kickoff("hello")

    release.set()
    assert invoke_done.wait(timeout=2.0)
    assert llm.calls == 1
    assert tool_calls == 0
