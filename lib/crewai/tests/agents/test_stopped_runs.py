"""A run whose caller has given up starts no new model request or tool call."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
import contextvars
import inspect
import json
import logging
import threading
from typing import Any
from unittest.mock import Mock

from pydantic import PrivateAttr
import pytest

from crewai import Agent, Crew, Process, Task
from crewai.agent.planning_config import PlanningConfig
from crewai.hooks import clear_before_tool_call_hooks, register_before_tool_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool
from crewai.utilities.converter import Converter
from crewai.utilities.planning_types import PlanStep
from crewai.utilities.reasoning_handler import (
    AgentReasoning,
    AgentReasoningOutput,
    ReasoningPlan,
)
from crewai.utilities.rpm_controller import RPMController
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
    kind: str = "model"
    answer: Any = None  # the answer to everything, or the error, if set
    _calls: Calls = PrivateAttr()
    _asked: int = PrivateAttr(default=0)

    def call(self, messages: Any, tools: Any = None, **_: Any) -> Any:
        if "Another task." in str(messages):
            return "Thought: done\nFinal Answer: another answer"
        self._calls.start(self.kind)
        if isinstance(self.answer, Exception):
            raise self.answer
        if self.answer is not None:
            return self.answer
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
    answer: Any = None,
    **kwargs: Any,
) -> Agent:
    llm = LoopingLLM(model="stub", native=native, batch=batch, answer=answer)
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

    async def time_out() -> int:
        with pytest.raises(TimeoutError, match="timed out after 1 seconds"):
            result = await asyncio.to_thread(run)
            if inspect.isawaitable(result):
                await result
        at_timeout = len(calls.started)
        calls.release.set()
        return at_timeout  # asyncio.run waits for the threads that are left

    at_timeout = asyncio.run(time_out())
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


@pytest.mark.parametrize(
    "options",
    [
        # A tool with a usage limit makes the batch run one call at a time.
        {"native": True, "batch": 3, "tool": {"max_usage_count": 50}},
        {"native": True, "batch": 12},  # 8 at most run at a time
        {"tool": {"fails": True}},
    ],
    ids=["batch one by one", "batch in parallel", "failed tool"],
)
@pytest.mark.parametrize("start", START)
def test_no_tool_call_follows_the_one_under_way(start, options, workers):
    calls = Calls("tool")
    agent = _mailer(calls, **options)

    assert _started_late(calls, lambda: START[start](agent), workers) == []


def _plan(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    """Give every agent a ready plan of ``steps`` steps that can run side by side."""
    numbers = range(1, steps + 1)
    todo = [PlanStep(step_number=n, description=f"Send {n}") for n in numbers]
    plan = ReasoningPlan(plan="Send them.", steps=todo, ready=True)
    output = AgentReasoningOutput(plan=plan)
    monkeypatch.setattr(AgentReasoning, "handle_agent_reasoning", lambda self: output)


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


@pytest.mark.parametrize("native, answer", [(False, None), (True, ValueError("no"))])
@pytest.mark.parametrize("start", ["crew.kickoff", "crew.akickoff", "agent.kickoff"])
def test_a_plan_is_not_asked_for_again(start, native, answer, workers):
    calls = Calls("model")
    # The stub's replies never say that the plan is ready. An error makes the
    # planner ask again without function calling.
    planning = PlanningConfig(max_attempts=4)
    agent = _mailer(calls, native=native, answer=answer, planning_config=planning)

    assert _started_late(calls, lambda: START[start](agent), workers) == []


@pytest.mark.parametrize("plan", [False, True], ids=["loop", "plan"])
@pytest.mark.parametrize("native", [False, True], ids=["text", "native"])
def test_no_tool_call_after_a_slow_hook(native, plan, workers, monkeypatch, request):
    _plan(monkeypatch, steps=1)
    calls = Calls("hook")
    register_before_tool_call_hook(lambda _: calls.start("hook"))
    request.addfinalizer(clear_before_tool_call_hooks)
    planning = PlanningConfig(reasoning_effort="low") if plan else None
    agent = _mailer(calls, native=native, planning_config=planning)

    assert _started_late(calls, lambda: START["crew.kickoff"](agent), workers) == []


@pytest.mark.parametrize("hold, answer", [("model", ""), ("wait", ""), ("wait", None)])
def test_no_model_call_after_a_wait(hold, answer, workers, monkeypatch):
    calls = Calls(hold)
    wait = "_wait_for_next_minute"
    monkeypatch.setattr(RPMController, wait, lambda self: calls.start("wait"))
    agent = _mailer(calls, answer=answer, max_rpm=1 if hold == "wait" else None)

    assert _started_late(calls, lambda: START["crew.kickoff"](agent), workers) == []


@pytest.mark.parametrize(
    "parsed", ["no JSON", '{"tool_name": "send_email", "arguments": {"to": "Bob"}}']
)
def test_no_call_after_a_model_parsed_the_tool_input(parsed, workers):
    calls = Calls("parse")
    parser = LoopingLLM(model="stub", kind="parse", answer=parsed)
    parser._calls = calls
    action = "Thought: go on\nAction: send_email\nAction Input: to Bob"
    agent = _mailer(calls, answer=action, function_calling_llm=parser)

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


def _stopped_run() -> contextvars.Context:
    """The context of a run whose outer run has been stopped."""
    with pytest.raises(TimeoutError, match="too late"):
        with stop_run_on(TimeoutError):
            with stop_run_on(TimeoutError):
                inner = contextvars.copy_context()
            raise TimeoutError("too late")
    return inner


def test_a_run_stops_with_the_run_it_was_started_from():
    with pytest.raises(TimeoutError, match="stopped before 'model call'"):
        _stopped_run().run(raise_if_run_stopped, "model call")
    raise_if_run_stopped("model call")  # the caller itself is not stopped


@pytest.mark.parametrize(
    "work",
    [
        lambda agent: agent.llm.summarize_messages([{"content": "a"}], [], False),
        lambda agent: _converter(agent).to_pydantic(),
        lambda agent: _converter(agent).to_json(),
        # Asks the model for a knowledge query before the executor starts.
        lambda agent: agent.execute_task(Task(description="d", expected_output="o")),
    ],
    ids=["summary", "to_pydantic", "to_json", "next task"],
)
def test_work_around_the_agent_loop_starts_no_model_call(work):
    calls = Calls("nothing")
    agent = _mailer(calls)
    agent.knowledge = Mock()

    with pytest.raises(TimeoutError, match="no longer waits"):
        _stopped_run().run(work, agent)
    assert calls.started == []


def _converter(agent: Agent) -> Converter:
    return Converter(text="t", llm=agent.llm, model=PlanStep, instructions="i")
