"""Regression tests for Agent.max_execution_time wall-clock enforcement."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from crewai import Agent, Task
from crewai.agent.planning_config import PlanningConfig
from crewai.agents.agent_executor import AgentExecutor
from crewai.lite_agent_output import LiteAgentOutput
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool
from crewai.utilities.planning_types import TodoItem, TodoList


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


class _SlowTool(BaseTool):
    name: str = "slow_tool"
    description: str = "A tool used to count invocations in timeout tests."
    calls: int = 0

    def _run(self, **kwargs: Any) -> str:
        self.calls += 1
        return "tool output"


class _DelayedActionLLM(BaseLLM):
    def __init__(self, release: threading.Event, responses: list[str]) -> None:
        super().__init__(model="delayed")
        object.__setattr__(self, "calls", 0)
        object.__setattr__(self, "_release", release)
        object.__setattr__(self, "_responses", responses)

    def call(self, messages: Any, **kwargs: Any) -> str:
        idx = self.calls
        self.calls += 1
        if idx == 0:
            self._release.wait(2)
        return self._responses[min(idx, len(self._responses) - 1)]

    async def acall(self, messages: Any, **kwargs: Any) -> str:
        return self.call(messages, **kwargs)

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


def test_agent_kickoff_stops_further_calls_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After TimeoutError, the worker thread must not start more LLM or tool calls."""
    release = threading.Event()
    invoke_done = threading.Event()
    tool = _SlowTool()
    llm = _DelayedActionLLM(
        release,
        ["Thought: need tool\nAction: slow_tool\nAction Input: {}"],
    )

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

    agent = Agent(
        role="Researcher",
        goal="Test",
        backstory="Test",
        llm=llm,
        tools=[tool],
        max_execution_time=1,
    )

    with pytest.raises(TimeoutError, match="execution timed out after 1 seconds"):
        agent.kickoff("hello")

    release.set()
    assert invoke_done.wait(timeout=2.0)
    assert llm.calls == 1
    assert tool.calls == 0


def test_agent_kickoff_stops_planning_and_step_executor_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With planning enabled, TimeoutError must stop StepExecutor and remaining plan steps."""
    release = threading.Event()
    invoke_done = threading.Event()
    tool = _SlowTool()
    llm = _DelayedActionLLM(
        release,
        ["Thought: need tool\nAction: slow_tool\nAction Input: {}"],
    )
    created_todos = TodoList(
        items=[
            TodoItem(step_number=1, description="First step", status="pending"),
            TodoItem(
                step_number=2,
                description="Second step",
                depends_on=[1],
                status="pending",
            ),
        ]
    )

    def fake_generate_plan(self: AgentExecutor) -> None:
        self.state.plan = "1. First step\n2. Second step"
        self.state.plan_ready = True
        self.state.todos = created_todos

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

    monkeypatch.setattr(AgentExecutor, "generate_plan", fake_generate_plan)
    monkeypatch.setattr(AgentExecutor, "invoke", tracked_invoke)

    agent = Agent(
        role="Researcher",
        goal="Test",
        backstory="Test",
        llm=llm,
        tools=[tool],
        planning_config=PlanningConfig(reasoning_effort="high"),
        max_execution_time=1,
    )

    with pytest.raises(TimeoutError, match="execution timed out after 1 seconds"):
        agent.kickoff("hello")

    release.set()
    assert invoke_done.wait(timeout=2.0)
    assert llm.calls == 1
    assert tool.calls == 0
    assert created_todos.items[1].status == "pending"


def test_agent_kickoff_refuses_retry_while_timed_out_worker_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retry on the same Agent must be refused until the abandoned worker exits."""
    release = threading.Event()
    invoke_done = threading.Event()
    llm = _DelayedActionLLM(
        release,
        ["Final Answer: late", "Final Answer: fresh"],
    )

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

    agent = Agent(
        role="Researcher",
        goal="Test",
        backstory="Test",
        llm=llm,
        max_execution_time=1,
    )

    with pytest.raises(TimeoutError, match="execution timed out after 1 seconds"):
        agent.kickoff("first")

    with pytest.raises(RuntimeError, match="still has an active execution"):
        agent.kickoff("second")

    release.set()
    assert invoke_done.wait(timeout=2.0)

    result = agent.kickoff("third")
    assert result.raw == "fresh"
