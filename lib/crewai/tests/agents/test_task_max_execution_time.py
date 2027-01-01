"""A task's max_execution_time stops the agent loop after the caller's TimeoutError."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any
from unittest.mock import patch

import pytest

from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool


@pytest.fixture(autouse=True)
def _wait_for_timed_out_runs():
    """A run past its time limit goes on in its worker until the call under way ends.

    It then fires the process-wide hooks, so without this a later test receives them.
    """
    before = set(threading.enumerate())
    yield
    for thread in set(threading.enumerate()) - before:
        if thread.name.startswith("ThreadPoolExecutor"):
            thread.join(timeout=10)
            assert not thread.is_alive()


class ScriptedLLM(BaseLLM):
    """Replies from a script in ReAct text and records every request."""

    def __init__(self, replies: list[str] | None = None, delay: float = 0.0):
        super().__init__(model="stub-model")
        self.replies = replies or []
        self.delay = delay
        self.calls: list[list[dict[str, Any]]] = []

    def call(self, messages: Any, **kwargs: Any) -> str:
        if self.delay:
            time.sleep(self.delay)
        self.calls.append([dict(m) for m in messages])
        index = len(self.calls) - 1
        if index < len(self.replies):
            return self.replies[index]
        return f"Thought: done\nFinal Answer: answer {len(self.calls)}"

    async def acall(self, messages: Any, **kwargs: Any) -> str:
        return self.call(messages, **kwargs)

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


class CountingTool(BaseTool):
    name: str = "Echo"
    description: str = "Echoes its input."
    called_at: list[float] = []

    def _run(self, text: str = "") -> str:
        self.called_at.append(time.monotonic())
        return f"echo: {text}"


def test_a_timed_out_task_starts_no_new_tool_or_model_call():
    calls = [
        f'Thought: keep going\nAction: Echo\nAction Input: {{"text": "{i}"}}'
        for i in range(10)
    ]
    tool = CountingTool(called_at=[])
    llm = ScriptedLLM(calls, delay=0.3)
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=llm,
        tools=[tool],
        max_iter=10,
        max_execution_time=1,
    )
    task = Task(
        description="Loop forever",
        expected_output="A confirmation.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task])

    with patch(
        "crewai.agents.agent_executor.repeated_tool_call_limit_reached",
        return_value=False,
    ):
        with pytest.raises(
            TimeoutError,
            match="Task 'Loop forever' execution timed out after 1 seconds",
        ):
            crew.kickoff()
        timed_out_at = time.monotonic()
        calls_at_timeout = len(llm.calls)
        time.sleep(1.5)

    assert tool.called_at
    assert max(tool.called_at) <= timed_out_at
    # A model call already under way may finish; no new one may start.
    assert len(llm.calls) <= calls_at_timeout + 1


def test_a_task_does_not_inherit_an_expired_kickoff_limit():
    llm = ScriptedLLM(["Thought: done\nFinal Answer: ok"])
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=llm,
        max_execution_time=30,
    )
    agent.create_agent_executor()
    # As a resumed kickoff leaves it, the executor holds an expired limit.
    agent.agent_executor.stop_after(0)

    task = Task(description="Email Bob.", expected_output="ok", agent=agent)
    result = Crew(agents=[agent], tasks=[task]).kickoff()

    assert result.raw == "ok"


def test_a_new_executor_for_a_task_gets_the_agents_limit():
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=ScriptedLLM(["Thought: done\nFinal Answer: ok"]),
        max_execution_time=30,
    )
    task = Task(description="Email Bob.", expected_output="ok", agent=agent)

    agent.create_agent_executor(tools=[], task=task)

    assert agent.agent_executor is not None
    time_left = agent.agent_executor.time_left()
    assert time_left is not None and time_left > 0

class TimeoutLLM(ScriptedLLM):
    """An LLM client whose own request times out before the task's deadline."""

    def call(self, messages: Any, **kwargs: Any) -> str:
        self.calls.append([dict(m) for m in messages])
        raise TimeoutError("upstream read timed out")


def test_a_user_timeout_error_before_the_deadline_keeps_its_own_error():
    llm = TimeoutLLM()
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=llm,
        max_execution_time=30,
    )
    task = Task(description="Email Bob.", expected_output="ok", agent=agent)
    crew = Crew(agents=[agent], tasks=[task])

    with pytest.raises(RuntimeError, match="upstream read timed out") as exc_info:
        crew.kickoff()

    assert "execution timed out after 30 seconds" not in str(exc_info.value)
    # It went through the normal error handling, which retried before raising.
    assert len(llm.calls) == agent.max_retry_limit + 1


def test_a_user_timeout_error_before_the_deadline_keeps_its_own_error_async():
    llm = TimeoutLLM()
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=llm,
        max_execution_time=30,
    )
    task = Task(description="Email Bob.", expected_output="ok", agent=agent)
    crew = Crew(agents=[agent], tasks=[task])

    with pytest.raises(RuntimeError, match="upstream read timed out") as exc_info:
        asyncio.run(crew.akickoff())

    assert "execution timed out after 30 seconds" not in str(exc_info.value)
    assert len(llm.calls) == agent.max_retry_limit + 1

