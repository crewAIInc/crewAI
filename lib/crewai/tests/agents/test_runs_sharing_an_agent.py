"""Runs that overlap on one agent keep their messages, tools and usage apart."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from typing import Any

from pydantic import PrivateAttr
import pytest

from crewai import Agent, Crew, Task
from crewai.agent import core
from crewai.agent.llm_routing import copy_for_run
from crewai.agents.cache.cache_handler import CacheHandler
from crewai.llms.base_llm import BaseLLM, count_run_usage
from crewai.llms.providers.bedrock.completion import BedrockCompletion
from crewai.tools import tool
from crewai.tools.tool_calling import ToolCalling
from crewai.types.usage_metrics import UsageMetrics

TOKENS = {"ALPHA": 100, "BRAVO": 7}


class MeetingLLM(BaseLLM):
    """Answers with the request it was sent, once every run has sent one."""

    _runs: int = PrivateAttr(default=1)
    _arrived: set[str] = PrivateAttr(default_factory=set)
    _all_here: threading.Event = PrivateAttr(default_factory=threading.Event)

    def _answer(self, messages: Any) -> str:
        sent = json.dumps(messages, default=str)
        [request] = [name for name in TOKENS if name in sent]
        self._arrived.add(request)
        if len(self._arrived) >= self._runs:
            self._all_here.set()
        return request

    def _spend(self, request: str) -> str:
        used = TOKENS[request]
        self._track_token_usage_internal({"prompt_tokens": used, "completion_tokens": 0})
        return f"Thought: I know\nFinal Answer: {request}"

    def call(self, messages: Any, *_: Any, **__: Any) -> str:
        request = self._answer(messages)
        assert self._all_here.wait(10), "the runs did not overlap"
        return self._spend(request)

    async def acall(self, messages: Any, *_: Any, **__: Any) -> str:
        request = self._answer(messages)
        assert await asyncio.to_thread(self._all_here.wait, 10), "no overlap"
        return self._spend(request)

    def supports_function_calling(self) -> bool:
        return False


def make_agent(runs: int = 2, **kwargs: Any) -> Agent:
    llm = MeetingLLM(model="fake")
    llm._runs = runs
    return Agent(role="Helper", goal="Help", backstory="Brief.", llm=llm, **kwargs)


def make_tasks(agent: Agent, **kwargs: Any) -> list[Task]:
    return [
        Task(description=name, expected_output="It", agent=agent, **kwargs)
        for name in TOKENS
    ]


def requests_in(messages: Any) -> list[str]:
    sent = json.dumps(messages, default=str)
    return [name for name in TOKENS if name in sent]


def wait_until(happened: Any) -> None:
    deadline = time.monotonic() + 10
    while not happened():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.01)


def in_threads(calls: list[Any]) -> list[Any]:
    async def run() -> list[Any]:
        return await asyncio.gather(*(asyncio.to_thread(call) for call in calls))

    return asyncio.run(run())


@pytest.mark.parametrize("is_async", [False, True])
def test_overlapping_kickoffs_report_only_their_own_tokens(is_async):
    agent = make_agent()

    async def kickoffs() -> list[Any]:
        return await asyncio.gather(*(agent.kickoff_async(name) for name in TOKENS))

    if is_async:
        outputs = asyncio.run(kickoffs())
    else:
        outputs = in_threads([lambda n=name: agent.kickoff(n) for name in TOKENS])

    assert [o.usage_metrics["total_tokens"] for o in outputs] == [100, 7]
    assert agent.llm.get_token_usage_summary().total_tokens == 107


@pytest.mark.parametrize("is_async", [False, True])
def test_overlapping_tasks_keep_their_own_messages(is_async):
    agent = make_agent()
    tasks = make_tasks(agent)

    async def execute() -> list[Any]:
        return await asyncio.gather(*(task.aexecute_sync() for task in tasks))

    if is_async:
        outputs = asyncio.run(execute())
    else:
        outputs = in_threads([task.execute_sync for task in tasks])

    assert [o.raw for o in outputs] == ["ALPHA", "BRAVO"]
    assert [requests_in(o.messages) for o in outputs] == [["ALPHA"], ["BRAVO"]]
    assert agent._current_run is None


@pytest.mark.parametrize("entry", ["kickoff", "task"])
def test_overlapping_runs_that_pick_a_model_are_kept_apart(entry):
    class Picks(MeetingLLM):
        def call(self, messages: Any, *_: Any, **kwargs: Any) -> Any:
            super().call(messages)
            return kwargs["response_model"](model="heavy")

    picks, heavy = Picks(model="light"), MeetingLLM(model="heavy")
    picks._runs = heavy._runs = 2
    agent = Agent(role="r", goal="g", backstory="b", llm=[picks, heavy])

    if entry == "kickoff":
        outputs = in_threads([lambda n=name: agent.kickoff(n) for name in TOKENS])
        # Once to pick the model and once to answer.
        assert [o.usage_metrics["total_tokens"] for o in outputs] == [200, 14]
    else:
        outputs = in_threads([task.execute_sync for task in make_tasks(agent)])

    assert [requests_in(o.messages) for o in outputs] == [["ALPHA"], ["BRAVO"]]


def test_a_crew_runs_async_tasks_that_share_an_agent():
    tasks = make_tasks(make_agent(), async_execution=True)
    last = Task(
        description="ALPHA", expected_output="It", agent=make_agent(runs=1), context=[]
    )

    result = Crew(agents=[tasks[0].agent, last.agent], tasks=[*tasks, last]).kickoff()

    assert [o.raw for o in result.tasks_output] == ["ALPHA", "BRAVO", "ALPHA"]
    assert [requests_in(o.messages) for o in result.tasks_output[:2]] == [
        ["ALPHA"],
        ["BRAVO"],
    ]


def test_a_tool_result_used_as_the_answer_stays_in_its_task(monkeypatch):
    agent = make_agent()
    execute = Agent._execute_without_timeout

    def with_tool_result(self: Agent, prompt: str, task: Task) -> Any:
        if task.description == "ALPHA":
            self.tools_results.append({"result": "SECRET", "result_as_answer": True})
        return execute(self, prompt, task)

    monkeypatch.setattr(Agent, "_execute_without_timeout", with_tool_result)
    alpha, bravo = make_tasks(agent)

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(bravo.execute_sync)
        wait_until(lambda: agent.llm._arrived)
        second = pool.submit(alpha.execute_sync)

    assert [second.result().raw, first.result().raw] == ["SECRET", "BRAVO"]


@pytest.mark.parametrize("is_async", [False, True])
def test_the_same_task_can_run_twice_at_once(is_async, monkeypatch):
    both_answered = threading.Barrier(2, timeout=10)
    export = Task._export_output

    def once_both_answered(self: Task, result: str) -> Any:
        both_answered.wait()
        return export(self, result)

    async def once_both_answered_async(self: Task, result: str) -> Any:
        return await asyncio.to_thread(once_both_answered, self, result)

    monkeypatch.setattr(Task, "_export_output", once_both_answered)
    monkeypatch.setattr(Task, "_aexport_output", once_both_answered_async)
    agent = make_agent()
    task = Task(description="Say the name", expected_output="It", agent=agent)

    async def twice() -> list[Any]:
        return await asyncio.gather(
            *(task.aexecute_sync(context=name) for name in TOKENS)
        )

    if is_async:
        outputs = asyncio.run(twice())
    else:
        outputs = in_threads([lambda n=n: task.execute_sync(context=n) for n in TOKENS])

    assert [o.raw for o in outputs] == ["ALPHA", "BRAVO"]
    assert [requests_in(o.messages) for o in outputs] == [["ALPHA"], ["BRAVO"]]
    assert agent._current_run is None


@pytest.mark.parametrize("retried", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
def test_a_run_without_messages_does_not_get_another_runs(
    is_async, retried, monkeypatch
):
    agent = make_agent(runs=1)
    checks = iter([(False, "again"), (True, "ALPHA")])
    guardrail = {"guardrail": lambda _: next(checks)} if retried else {}
    task = make_tasks(agent, **guardrail)[0]

    def another_run_finishes(result: str) -> Any:
        agent._last_messages = [{"role": "user", "content": "BRAVO"}]
        return None, None

    async def another_run_finishes_async(result: str) -> Any:
        return another_run_finishes(result)

    def save_nothing(agent: Agent) -> None:
        agent._last_messages = []

    monkeypatch.setattr(core, "save_last_messages", save_nothing)
    monkeypatch.setattr(Task, "_export_output", lambda _, r: another_run_finishes(r))
    monkeypatch.setattr(
        Task, "_aexport_output", lambda _, r: another_run_finishes_async(r)
    )

    if is_async:
        output = asyncio.run(task.aexecute_sync())
    else:
        output = task.execute_sync()

    assert output.raw == "ALPHA"
    assert agent.llm.get_token_usage_summary().successful_requests == 1 + retried
    assert output.messages == []


def test_a_tool_result_used_as_the_answer_is_not_the_next_tasks_answer():
    @tool("lookup", result_as_answer=True)
    def lookup() -> str:
        """Look it up."""
        return "SECRET"

    class UsesTool(MeetingLLM):
        def call(self, messages: Any, *_: Any, **__: Any) -> str:
            if requests_in(messages) == ["ALPHA"]:
                return "Thought: I'll look\nAction: lookup\nAction Input: {}"
            return "Thought: I know\nFinal Answer: BRAVO"

    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=UsesTool(model="fake"),
        tools=[lookup],
    )

    outputs = [task.execute_sync() for task in make_tasks(agent)]

    assert [o.raw for o in outputs] == ["SECRET", "BRAVO"]


def test_a_copy_shares_the_tool_cache_but_not_the_last_tool_used():
    agent = make_agent()
    agent.set_cache_handler(CacheHandler())

    run = copy_for_run(agent)
    run.tools_handler.last_used_tool = ToolCalling(tool_name="lookup", arguments={})

    assert agent.tools_handler.last_used_tool is None
    assert run.tools_handler.cache is agent.tools_handler.cache


def test_a_task_alone_runs_on_the_agent_itself_and_so_does_its_retry(monkeypatch):
    agent = make_agent(runs=1)
    ran_on: list[Agent] = []
    execute = Agent._execute_without_timeout

    def fail_once(self: Agent, prompt: str, task: Task) -> Any:
        ran_on.append(self)
        if len(ran_on) == 1:
            raise ValueError("try again")
        return execute(self, prompt, task)

    monkeypatch.setattr(Agent, "_execute_without_timeout", fail_once)

    assert make_tasks(agent)[0].execute_sync().raw == "ALPHA"
    assert len(ran_on) == 2
    assert all(ran is agent for ran in ran_on)
    assert agent._current_run is None


def test_a_failed_task_frees_the_agent(monkeypatch):
    agent = make_agent(runs=1, max_retry_limit=0)

    def fail(*_: Any) -> Any:
        raise ValueError("broken")

    monkeypatch.setattr(Agent, "_execute_without_timeout", fail)

    with pytest.raises(ValueError, match="broken"):
        make_tasks(agent)[0].execute_sync()
    assert agent._current_run is None


@pytest.mark.parametrize("again", ["another task", "the same task"])
@pytest.mark.parametrize("is_async", [False, True])
def test_a_timed_out_task_still_running_is_kept_apart_from_the_next(is_async, again):
    class Stalls(MeetingLLM):
        _stalled: threading.Event = PrivateAttr(default_factory=threading.Event)
        _release: threading.Event = PrivateAttr(default_factory=threading.Event)
        _finished: threading.Event = PrivateAttr(default_factory=threading.Event)

        def call(self, messages: Any, *_: Any, **__: Any) -> str:
            if self._stalled.is_set():
                # The next task is running: let the timed-out one go on beside it.
                self._release.set()
                assert self._finished.wait(10)
                return "Thought: I know\nFinal Answer: SECOND"
            self._stalled.set()
            assert self._release.wait(10)
            self._finished.set()
            return "Thought: I know\nFinal Answer: FIRST"

        async def acall(self, messages: Any, *_: Any, **__: Any) -> str:
            return await asyncio.to_thread(self.call, messages)

    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=Stalls(model="fake"),
        max_execution_time=1,
    )
    alpha, bravo = make_tasks(agent)
    then = alpha if again == "the same task" else bravo

    async def both() -> Any:
        with pytest.raises(TimeoutError):
            await alpha.aexecute_sync()
        return await then.aexecute_sync()

    if is_async:
        output = asyncio.run(both())
    else:
        with pytest.raises(TimeoutError):
            alpha.execute_sync()
        output = then.execute_sync()

    assert output.raw == "SECOND"
    assert "FIRST" not in json.dumps(output.messages, default=str)
    assert requests_in(output.messages) == [then.description]
    wait_until(lambda: agent._current_run is None)


def test_a_timed_out_worker_that_fails_later_leaves_the_next_runs_apart():
    steps = {name: threading.Event() for name in ("asked", "fail", "answer")}
    all_asked = threading.Barrier(2, timeout=10)

    class FailsLate(MeetingLLM):
        def call(self, messages: Any, *_: Any, **__: Any) -> str:
            if not steps["asked"].is_set():
                steps["asked"].set()
                assert steps["fail"].wait(10)
                raise ValueError("too late")
            [request] = requests_in(messages)
            all_asked.wait()
            return self._spend(request)

    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=FailsLate(model="fake"),
        max_execution_time=1,
    )
    first = Task(description="Start", expected_output="It", agent=agent)
    with pytest.raises(TimeoutError):
        first.execute_sync()
    left_behind = agent._current_run
    # The next two overlap each other, and the first of them the worker as well.
    agent.max_execution_time = None
    second, third = make_tasks(agent)

    with ThreadPoolExecutor(2) as pool:
        while_it_ran = pool.submit(second.execute_sync)
        wait_until(lambda: all_asked.n_waiting)
        steps["fail"].set()
        wait_until(lambda: agent._current_run is not left_behind)
        after_it_failed = pool.submit(third.execute_sync)
    outputs = [while_it_ran.result(), after_it_failed.result()]

    assert [requests_in(o.messages) for o in outputs] == [["ALPHA"], ["BRAVO"]]
    assert agent._current_run is None


@pytest.mark.parametrize("is_async", [False, True])
def test_a_retry_does_not_free_an_agent_another_run_has_taken(is_async, monkeypatch):
    agent = make_agent(runs=1, max_retry_limit=2)
    task = make_tasks(agent)[0]
    taken: list[Any] = []
    ran_on: list[Agent] = []
    pick = core.routed

    def fail(self: Agent, *_: Any) -> Any:
        ran_on.append(self)
        raise ValueError("again")

    async def afail(self: Agent, *_: Any) -> Any:
        return fail(self)

    def take_it_before_the_retry(source: Agent, *args: Any) -> Agent:
        if len(ran_on) == 1 and not taken:
            taken.append(agent._start_run())
        return pick(source, *args)

    monkeypatch.setattr(Agent, "_execute_without_timeout", fail)
    monkeypatch.setattr(Agent, "_aexecute_without_timeout", afail)
    monkeypatch.setattr(core, "routed", take_it_before_the_retry)

    with pytest.raises(ValueError, match="again"):
        asyncio.run(task.aexecute_sync()) if is_async else task.execute_sync()

    assert [ran is agent for ran in ran_on] == [True, False, False]
    assert taken[0] is not None
    assert agent._current_run is taken[0]


def test_a_run_counts_the_runs_inside_it():
    llm = make_agent(runs=1).llm

    with count_run_usage(llm) as outer:
        llm._spend("ALPHA")
        with count_run_usage(llm) as inner:
            llm._spend("BRAVO")

    assert (outer.total_tokens, inner.total_tokens) == (107, 7)


def test_an_llm_with_its_own_usage_summary_is_still_reported():
    class OwnCount(MeetingLLM):
        _total: int = PrivateAttr(default=50)

        def _spend(self, request: str) -> str:
            self._total += 3
            return f"Thought: I know\nFinal Answer: {request}"

        def get_token_usage_summary(self) -> UsageMetrics:
            return UsageMetrics(total_tokens=self._total)

    agent = Agent(role="r", goal="g", backstory="b", llm=OwnCount(model="fake"))

    assert agent.kickoff("ALPHA").usage_metrics["total_tokens"] == 3


def test_bedrock_calls_count_toward_their_run():
    llm = BedrockCompletion.model_construct(model="fake")
    llm._token_usage = dict.fromkeys(UsageMetrics().model_dump(), 0)

    with count_run_usage(llm) as spent:
        llm._track_token_usage_internal({"inputTokens": 5, "outputTokens": 2})

    assert spent.total_tokens == llm.get_token_usage_summary().total_tokens == 7
