"""A run whose caller has given up starts no new model request or tool call."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
import contextvars
import json
import logging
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
from crewai.utilities.run_stop import raise_if_run_stopped, stop_run_on


TIMED_OUT = "Task 'Email Bob.' execution timed out after 1 seconds"


class Calls:
    """Records each call as it starts, and holds the first of one kind."""

    def __init__(self, hold: str) -> None:
        self.started: list[str] = []
        self.release = threading.Event()
        self._hold = hold

    def start(self, kind: str) -> None:
        self.started.append(kind)
        if kind == self._hold:
            assert self.release.wait(20)


class LoopingLLM(BaseLLM):
    """Asks for the tool again and again, and for nothing in 'Another task.'."""

    llm_type: str = "looping_stub"
    native: bool = False
    batch: int = 1
    _calls: Calls = PrivateAttr()
    _asked: int = PrivateAttr(default=0)

    def call(self, messages: Any, tools: Any = None, **_: Any) -> Any:
        if "Another task." in str(messages):
            return "Thought: done\nFinal Answer: another answer"
        self._calls.start("model")
        self._asked += 1
        if self._asked > 6:
            return "Thought: done\nFinal Answer: done"
        names = [t["function"]["name"] for t in tools or []]
        if "delegate_work_to_coworker" in names:
            work = {"task": "Email Bob.", "context": "none", "coworker": "Mailer"}
            return [_tool_call("delegate_work_to_coworker", work, self._asked)]
        # A new input each time: a repeated call would be answered from cache.
        inputs = [{"to": f"{self._asked}-{n}"} for n in range(self.batch)]
        if self.native:
            return [_tool_call("send_email", i, i["to"]) for i in inputs]
        return f"Thought: go on\nAction: send_email\nAction Input: {json.dumps(inputs[0])}"

    async def acall(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self.call, messages, *args, **kwargs)

    def supports_function_calling(self) -> bool:
        return self.native

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


def _tool_call(name: str, arguments: dict[str, str], call_id: Any) -> dict[str, Any]:
    return {
        "id": f"call_{call_id}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class SendEmail(BaseTool):
    name: str = "send_email"
    description: str = "Sends an email."
    fails: bool = False
    _calls: Calls = PrivateAttr()

    def _run(self, to: str) -> str:
        self._calls.start("tool")
        if self.fails:
            raise ValueError("no route to the mail server")
        return f"sent to {to}"


def _mailer(
    calls: Calls,
    *,
    native: bool = False,
    batch: int = 1,
    tool: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Agent:
    llm = LoopingLLM(model="stub", native=native, batch=batch)
    send_email = SendEmail(**(tool or {}))
    llm._calls = send_email._calls = calls
    options = {"tools": [send_email], "max_execution_time": 1, **kwargs}
    return Agent(role="Mailer", goal="g", backstory="b", llm=llm, **options)


def _crew(agent: Agent, description: str = "Email Bob.", **kwargs: Any) -> Crew:
    task = Task(description=description, expected_output="ok", agent=agent)
    return Crew(agents=[agent], tasks=[task], **kwargs)


START: dict[str, Callable[[Agent], Any]] = {
    "crew.kickoff": lambda agent: _crew(agent).kickoff(),
    "crew.kickoff_async": lambda agent: _crew(agent).kickoff_async(),
    "crew.akickoff": lambda agent: _crew(agent).akickoff(),
    "agent.kickoff": lambda agent: agent.kickoff("Email Bob."),
    "agent.kickoff_async": lambda agent: agent.kickoff_async("Email Bob."),
}


@pytest.fixture
def workers() -> Iterator[Callable[[], None]]:
    """Waits until the runs started in the test have ended, also after it."""
    before = set(threading.enumerate())

    def join() -> None:
        for thread in set(threading.enumerate()) - before:
            if thread.name.startswith(("ThreadPoolExecutor", "asyncio_")):
                thread.join(timeout=20)
                assert not thread.is_alive()

    yield join
    join()


def _started_late(
    calls: Calls, run: Callable[[], Any], workers: Callable[[], None]
) -> list[str]:
    """Time ``run`` out, let the held call finish, and return what started after."""

    async def wait_for_it(awaitable: Any) -> int:
        with pytest.raises(TimeoutError, match="timed out after 1 seconds"):
            await awaitable
        at_timeout = len(calls.started)
        calls.release.set()
        return at_timeout  # asyncio.run waits for the threads that are left

    try:
        result = run()
    except TimeoutError as e:
        assert "timed out after 1 seconds" in str(e)
        at_timeout = len(calls.started)
        calls.release.set()
    else:
        at_timeout = asyncio.run(wait_for_it(result))
    workers()
    return calls.started[at_timeout:]


@pytest.mark.parametrize("hold", ["model", "tool"])
@pytest.mark.parametrize("native", [False, True], ids=["text", "native"])
@pytest.mark.parametrize("start", ["crew.kickoff", "crew.kickoff_async"])
def test_a_timed_out_task_starts_no_new_call(start, native, hold, workers, caplog):
    calls = Calls(hold)
    agent = _mailer(calls, native=native)

    assert _started_late(calls, lambda: START[start](agent), workers) == []
    errors = [r.message for r in caplog.records if r.levelno >= logging.ERROR]
    assert not [e for e in errors if "no longer waits" in e]


@pytest.mark.parametrize("start", START)
def test_the_rest_of_a_batch_of_tool_calls_does_not_start(start, workers):
    calls = Calls("tool")
    # A tool with a usage limit makes the batch run one call at a time.
    agent = _mailer(calls, native=True, batch=3, tool={"max_usage_count": 50})

    assert _started_late(calls, lambda: START[start](agent), workers) == []


def test_a_parallel_batch_starts_no_call_that_still_waits_for_a_worker(workers):
    calls = Calls("tool")
    agent = _mailer(calls, native=True, batch=12)  # 8 at most run at a time

    assert _started_late(calls, lambda: START["crew.kickoff"](agent), workers) == []


def _plan(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    """Give every agent a ready plan of ``steps`` steps that can run side by side."""
    plan = ReasoningPlan(
        plan="Send them.",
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


@pytest.mark.parametrize("native", [False, True], ids=["text", "native"])
@pytest.mark.parametrize("start", START)
def test_a_step_of_a_plan_starts_no_new_call(start, native, workers, monkeypatch):
    _plan(monkeypatch, steps=1)
    calls = Calls("tool")
    agent = _mailer(
        calls, native=native, planning_config=PlanningConfig(reasoning_effort="low")
    )

    assert _started_late(calls, lambda: START[start](agent), workers) == []


def test_parallel_steps_of_a_plan_are_not_judged(workers, monkeypatch):
    _plan(monkeypatch, steps=2)
    calls = Calls("tool")
    planning = PlanningConfig(reasoning_effort="medium")
    agent = _mailer(calls, native=True, planning_config=planning)

    assert _started_late(calls, lambda: START["crew.kickoff"](agent), workers) == []


@pytest.mark.parametrize("start", ["crew.kickoff", "crew.akickoff", "agent.kickoff"])
def test_a_plan_is_not_refined_any_further(start, workers):
    calls = Calls("model")
    # The stub's replies never say that the plan is ready.
    agent = _mailer(calls, planning_config=PlanningConfig(max_attempts=4))

    assert _started_late(calls, lambda: START[start](agent), workers) == []


def test_a_failed_tool_is_not_tried_again(workers):
    calls = Calls("tool")
    agent = _mailer(calls, tool={"fails": True})

    assert _started_late(calls, lambda: START["crew.kickoff"](agent), workers) == []


@pytest.mark.parametrize("start", ["kickoff", "akickoff"])
def test_a_coworker_stops_with_the_manager_that_delegated_to_it(start, workers):
    calls = Calls("tool")
    coworker = _mailer(calls, native=True, max_execution_time=None)
    manager = _mailer(calls, native=True, tools=[], allow_delegation=True)
    manager.role = "Manager"
    crew = Crew(
        agents=[coworker],
        tasks=[Task(description="Email Bob.", expected_output="ok")],
        process=Process.hierarchical,
        manager_agent=manager,
    )

    assert _started_late(calls, getattr(crew, start), workers) == []
    assert "tool" in calls.started  # the coworker was at work


def test_the_next_crew_of_the_agent_does_not_let_the_old_run_go_on(workers):
    calls = Calls("tool")
    agent = _mailer(calls)
    with pytest.raises(TimeoutError, match=TIMED_OUT):
        _crew(agent).kickoff()
    at_timeout = len(calls.started)

    result = _crew(agent, "Another task.").kickoff()
    calls.release.set()
    workers()

    assert result.raw == "another answer"
    assert calls.started[at_timeout:] == []


@pytest.mark.parametrize("stream", [False, True])
def test_a_cancelled_kickoff_async_starts_no_new_call(stream, workers):
    calls = Calls("tool")
    crew = _crew(_mailer(calls, max_execution_time=None), stream=stream)

    async def consume() -> None:
        output = await crew.kickoff_async()
        if stream:
            async for _ in output:
                pass

    async def cancel_it() -> int:
        run = asyncio.create_task(consume())
        while "tool" not in calls.started:
            await asyncio.sleep(0.01)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        at_cancel = len(calls.started)
        calls.release.set()
        return at_cancel

    at_cancel = asyncio.run(cancel_it())
    workers()

    assert calls.started[at_cancel:] == []


def test_work_left_by_a_run_that_ended_in_time_goes_on():
    with stop_run_on(TimeoutError):
        left = contextvars.copy_context()

    left.run(raise_if_run_stopped, "model call")


def test_a_run_stops_with_the_run_it_was_started_from():
    with pytest.raises(TimeoutError, match="too late"):
        with stop_run_on(TimeoutError):
            with stop_run_on(TimeoutError):
                inner = contextvars.copy_context()
            raise TimeoutError("too late")

    with pytest.raises(TimeoutError, match="stopped before 'model call'"):
        inner.run(raise_if_run_stopped, "model call")
    raise_if_run_stopped("model call")  # the caller itself is not stopped
