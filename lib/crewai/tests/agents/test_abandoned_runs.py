"""An abandoned run starts no new model request or tool call."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
import inspect
import json
import threading
from typing import Any

from pydantic import PrivateAttr
import pytest

from crewai import Agent, Crew, Process, Task
from crewai.agent.planning_config import PlanningConfig
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool
from crewai.utilities.planning_types import PlanStep
from crewai.utilities.reasoning_handler import (
    AgentReasoning,
    AgentReasoningOutput,
    ReasoningPlan,
)


class Trace:
    """Records calls as they start; the first call of one kind waits for release."""

    def __init__(self, hold: str) -> None:
        self.started: list[str] = []
        self._hold = hold
        self._release = threading.Event()

    def start(self, kind: str) -> None:
        self.started.append(kind)
        if kind == self._hold and not self._release.wait(20):
            raise AssertionError("held call was never released")

    def release(self) -> None:
        self._release.set()


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {
        "id": f"call_{call_id}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


class LoopLLM(BaseLLM):
    """Keeps asking for a tool call until it has answered a few times."""

    llm_type: str = "loop_stub"
    native: bool = False
    batch: int = 1
    _trace: Trace = PrivateAttr()
    _turns: int = PrivateAttr(default=0)

    def call(self, messages: Any, tools: Any = None, **_: Any) -> Any:
        if "Second run." in str(messages):
            return "Thought: done\nFinal Answer: second answer"
        self._trace.start("model")
        self._turns += 1
        if self._turns > 6:
            return "Thought: done\nFinal Answer: done"
        tool_names = [t["function"]["name"] for t in tools or []]
        if "delegate_work_to_coworker" in tool_names:
            return [
                _call(
                    "delegate_work_to_coworker",
                    {"task": "Email Bob.", "context": "none", "coworker": "Mailer"},
                    f"d{self._turns}",
                )
            ]
        targets = [{"to": f"rcpt-{self._turns}-{i}"} for i in range(self.batch)]
        if self.native:
            return [
                _call("send_email", target, f"{self._turns}-{i}")
                for i, target in enumerate(targets)
            ]
        return (
            "Thought: again\nAction: send_email\n"
            f"Action Input: {json.dumps(targets[0])}"
        )

    async def acall(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self.call, messages, *args, **kwargs)

    def supports_function_calling(self) -> bool:
        return self.native

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


class EmailTool(BaseTool):
    name: str = "send_email"
    description: str = "Sends an email."
    fails: bool = False
    _trace: Trace = PrivateAttr()

    def _run(self, to: str) -> str:
        self._trace.start("tool")
        if self.fails:
            raise ValueError("smtp refused the message")
        return f"sent to {to}"


def make_agent(
    trace: Trace,
    *,
    native: bool = False,
    batch: int = 1,
    timeout: int | None = 1,
    with_tool: bool = True,
    tool_kwargs: dict[str, Any] | None = None,
    **extra: Any,
) -> Agent:
    llm = LoopLLM(model="stub-model", native=native, batch=batch)
    llm._trace = trace
    tools: list[BaseTool] = []
    if with_tool:
        email = EmailTool(**(tool_kwargs or {}))
        email._trace = trace
        tools = [email]
    return Agent(
        role="Mailer",
        goal="g",
        backstory="b",
        llm=llm,
        tools=tools,
        max_execution_time=timeout,
        **extra,
    )


def make_crew(agent: Agent, description: str = "Email Bob.", **extra: Any) -> Crew:
    task = Task(description=description, expected_output="ok", agent=agent)
    return Crew(agents=[agent], tasks=[task], **extra)


def _start(name: str, agent: Agent) -> Callable[[], Any]:
    if name == "kickoff":
        return lambda: make_crew(agent).kickoff()
    if name == "kickoff_async":
        return lambda: make_crew(agent).kickoff_async()
    if name == "akickoff":
        return lambda: make_crew(agent).akickoff()
    if name == "agent_kickoff":
        return lambda: agent.kickoff("Email Bob.")
    if name == "agent_kickoff_async":
        return lambda: agent.kickoff_async("Email Bob.")
    raise ValueError(name)


@pytest.fixture
def workers() -> Iterator[Callable[[], None]]:
    """Waits for worker threads created by a test to finish."""
    before = set(threading.enumerate())

    def join() -> None:
        for _ in range(3):
            for thread in set(threading.enumerate()) - before:
                if thread.is_alive() and thread.name.startswith(
                    ("ThreadPoolExecutor", "asyncio_")
                ):
                    thread.join(timeout=15)
        left = [
            thread
            for thread in set(threading.enumerate()) - before
            if thread.is_alive()
            and thread.name.startswith(("ThreadPoolExecutor", "asyncio_"))
        ]
        assert not left, f"worker threads still running: {[t.name for t in left]}"

    yield join
    join()


def _timed_starts(
    trace: Trace,
    action: Callable[[], Any],
    workers: Callable[[], None],
) -> list[str]:
    """Runs ``action`` until its timeout, then returns calls started after it."""
    outcome: Any = None
    try:
        outcome = action()
    except TimeoutError as exc:
        assert "timed out after 1 seconds" in str(exc), str(exc)
        at_timeout = len(trace.started)
        trace.release()
    except BaseException:
        trace.release()
        raise
    else:
        if inspect.iscoroutine(outcome):

            async def waiter() -> int | None:
                at: int | None = None
                try:
                    await outcome
                except TimeoutError as exc:
                    assert "timed out after 1 seconds" in str(exc), str(exc)
                    at = len(trace.started)
                finally:
                    trace.release()
                return at

            at_timeout = asyncio.run(waiter())
            if at_timeout is None:
                raise AssertionError("expected the run to time out")
        else:
            trace.release()
            raise AssertionError("expected the run to time out")
    workers()
    return trace.started[at_timeout:]


def _install_ready_plan(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    plan = ReasoningPlan(
        plan="Send the message.",
        steps=[
            PlanStep(step_number=n, description=f"Send {n}", depends_on=[])
            for n in range(1, steps + 1)
        ],
        ready=True,
    )
    monkeypatch.setattr(
        AgentReasoning,
        "handle_agent_reasoning",
        lambda self: AgentReasoningOutput(plan=plan),
    )


def test_reused_agent_does_not_revive_the_timed_out_run(workers):
    trace = Trace("tool")
    agent = make_agent(trace)
    try:
        make_crew(agent).kickoff()
    except TimeoutError as exc:
        assert "timed out after 1 seconds" in str(exc)
        at_timeout = len(trace.started)
    else:
        raise AssertionError("expected the first run to time out")

    second = make_crew(agent, "Second run.").kickoff()
    trace.release()
    workers()

    assert second.raw == "second answer"
    assert trace.started[at_timeout:] == []


@pytest.mark.parametrize("start", ["kickoff", "akickoff"])
def test_manager_timeout_stops_coworker_without_own_limit(start, workers):
    trace = Trace("tool")
    coworker = make_agent(trace, native=True, timeout=None)
    manager = make_agent(trace, native=True, timeout=1, with_tool=False)
    manager.role = "Manager"
    crew = Crew(
        agents=[coworker],
        tasks=[Task(description="Email Bob.", expected_output="ok")],
        process=Process.hierarchical,
        manager_agent=manager,
    )
    action = crew.kickoff if start == "kickoff" else crew.akickoff

    late = _timed_starts(trace, action, workers)

    assert "tool" in trace.started
    assert late == []


@pytest.mark.parametrize("native", [False, True], ids=["text", "native"])
@pytest.mark.parametrize("start", ["kickoff", "kickoff_async", "akickoff"])
def test_plan_step_starts_no_calls_after_timeout(start, native, workers, monkeypatch):
    _install_ready_plan(monkeypatch, steps=1)
    trace = Trace("tool")
    agent = make_agent(
        trace,
        native=native,
        planning_config=PlanningConfig(reasoning_effort="low"),
    )

    assert _timed_starts(trace, _start(start, agent), workers) == []


def test_parallel_plan_steps_stop_after_timeout(workers, monkeypatch):
    _install_ready_plan(monkeypatch, steps=2)
    trace = Trace("tool")
    agent = make_agent(
        trace,
        native=True,
        planning_config=PlanningConfig(reasoning_effort="medium"),
    )

    assert _timed_starts(trace, _start("kickoff", agent), workers) == []


@pytest.mark.parametrize("start", ["kickoff", "akickoff", "agent_kickoff"])
def test_plan_refinement_stops_after_timeout(start, workers):
    trace = Trace("model")
    agent = make_agent(trace, planning_config=PlanningConfig(max_attempts=4))

    assert _timed_starts(trace, _start(start, agent), workers) == []


@pytest.mark.parametrize("start", ["kickoff", "akickoff"])
def test_failing_tool_is_not_retried_after_timeout(start, workers):
    trace = Trace("tool")
    agent = make_agent(trace, native=False, tool_kwargs={"fails": True})

    assert _timed_starts(trace, _start(start, agent), workers) == []


@pytest.mark.parametrize("start", ["kickoff", "kickoff_async", "akickoff"])
def test_rest_of_a_sequential_tool_batch_does_not_start(start, workers):
    trace = Trace("tool")
    agent = make_agent(
        trace,
        native=True,
        batch=3,
        tool_kwargs={"max_usage_count": 50},
    )

    assert _timed_starts(trace, _start(start, agent), workers) == []


@pytest.mark.parametrize("start", ["kickoff", "kickoff_async"])
def test_queued_parallel_tool_batch_does_not_start(start, workers):
    trace = Trace("tool")
    agent = make_agent(trace, native=True, batch=12)

    assert _timed_starts(trace, _start(start, agent), workers) == []


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
def test_cancelled_kickoff_async_starts_no_new_calls(stream, workers):
    trace = Trace("tool")
    agent = make_agent(trace, timeout=None)
    crew = make_crew(agent, stream=stream)

    async def scenario() -> int:
        async def consume() -> None:
            output = await crew.kickoff_async()
            if stream:
                async for _ in output:
                    pass

        task = asyncio.create_task(consume())
        for _ in range(2000):
            if "tool" in trace.started:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        at_cancel = len(trace.started)
        trace.release()
        return at_cancel

    at_cancel = asyncio.run(scenario())
    workers()

    assert trace.started[at_cancel:] == []
