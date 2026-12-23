"""Runs that overlap on one agent keep their messages, tools and usage apart."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from pydantic import PrivateAttr
import pytest

from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM, count_run_usage
from crewai.llms.providers.bedrock.completion import BedrockCompletion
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
    assert agent._running_task is None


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
    # ALPHA is the one that overlaps, so it is the one that runs on a copy.
    alpha, bravo = make_tasks(agent)
    assert agent._start_task(bravo)

    outputs = in_threads([alpha.execute_sync, bravo.execute_sync])

    assert [o.raw for o in outputs] == ["SECRET", "BRAVO"]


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
    assert agent._running_task is None


def test_a_failed_task_frees_the_agent(monkeypatch):
    agent = make_agent(runs=1, max_retry_limit=0)

    def fail(*_: Any) -> Any:
        raise ValueError("broken")

    monkeypatch.setattr(Agent, "_execute_without_timeout", fail)

    with pytest.raises(ValueError, match="broken"):
        make_tasks(agent)[0].execute_sync()
    assert agent._running_task is None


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
