"""Regression tests for the per-task Agent retry budget."""

from unittest.mock import patch

from crewai import Agent, Task
from crewai.agent.spreadsheet_inputs import SpreadsheetInputs, _trusted_urls
from crewai.agents.agent_executor import AgentExecutor
import pytest


def _make_agent(max_retry_limit: int = 1) -> Agent:
    return Agent(
        role="researcher",
        goal="test goal",
        backstory="test backstory",
        max_retry_limit=max_retry_limit,
    )


def test_retry_budget_is_per_task() -> None:
    """Retries spent on one task must not consume another task's budget."""
    agent = _make_agent(max_retry_limit=1)
    first_task = Task(description="first task", expected_output="o1", agent=agent)
    second_task = Task(description="second task", expected_output="o2", agent=agent)
    agent.create_agent_executor(task=first_task)

    with patch.object(AgentExecutor, "invoke") as invoke_mock:
        invoke_mock.side_effect = Exception("transient failure")

        with pytest.raises(Exception, match="transient failure"):
            agent.execute_task(task=first_task)
        assert invoke_mock.call_count == 2  # initial attempt + one retry

        with pytest.raises(Exception, match="transient failure"):
            agent.execute_task(task=second_task)
        # The second task gets its own initial attempt and one retry; without a
        # per-task counter it raises after a single call (3 in total).
        assert invoke_mock.call_count == 4


def test_retry_budget_is_not_reset_by_another_task_starting() -> None:
    """Another task's prepare/finalize must not extend an in-flight retry chain."""
    agent = _make_agent(max_retry_limit=1)
    first_task = Task(description="first task", expected_output="o1", agent=agent)
    second_task = Task(description="second task", expected_output="o2", agent=agent)
    agent.create_agent_executor(task=first_task)

    calls = 0

    def invoke_side_effect(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            # A concurrent task on the same agent enters and leaves while the
            # first task is between its attempt and its retry.
            agent._prepare_task_execution(second_task, None)
            agent._finalize_task_execution(second_task, "done")
        raise Exception("transient failure")

    with patch.object(AgentExecutor, "invoke", side_effect=invoke_side_effect):
        with pytest.raises(Exception, match="transient failure"):
            agent.execute_task(task=first_task)

    # Initial attempt plus the one retry ``max_retry_limit=1`` allows. Resetting
    # the budget from the other task's lifecycle would let a third attempt run.
    assert calls == 2


@pytest.mark.asyncio
async def test_async_retry_budget_is_per_task() -> None:
    """The spreadsheet execution wrapper must carry the async retry count."""
    agent = _make_agent(max_retry_limit=1)
    tasks = [
        Task(description=name, expected_output="output", agent=agent)
        for name in ("first task", "second task")
    ]
    with patch.object(
        Agent,
        "_aexecute_without_timeout",
        side_effect=RuntimeError("transient failure"),
    ) as execute_mock:
        for task in tasks:
            with pytest.raises(RuntimeError, match="transient failure"):
                await agent.aexecute_task(task)

    assert execute_mock.await_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("async_execution", [False, True])
async def test_retries_keep_spreadsheet_trust_and_restore_the_outer_scope(
    async_execution: bool,
) -> None:
    agent = _make_agent(max_retry_limit=1)
    task = Task(description="Read the sheet", expected_output="output", agent=agent)
    urls = frozenset({"https://example.test/input.xlsx"})
    spreadsheets = SpreadsheetInputs(urls=urls)
    previous_scope = _trusted_urls.get()
    observed_urls = []

    def fail(*args, **kwargs):
        observed_urls.append(_trusted_urls.get())
        raise RuntimeError("transient failure")

    method = (
        "_aexecute_without_timeout" if async_execution else "_execute_without_timeout"
    )
    with (
        patch("crewai.agent.core.read_spreadsheet_inputs", return_value=spreadsheets),
        patch.object(Agent, method, side_effect=fail),
        pytest.raises(RuntimeError, match="transient failure"),
    ):
        if async_execution:
            await agent.aexecute_task(task)
        else:
            agent.execute_task(task)

    assert observed_urls == [urls, urls]
    assert _trusted_urls.get() == previous_scope


@pytest.mark.asyncio
@pytest.mark.parametrize("async_execution", [False, True])
async def test_a2a_wrapped_agent_retries_without_kwarg_error(
    async_execution: bool,
) -> None:
    """A2A wrappers must forward _retry_count directly without re-fetching cards."""
    from crewai.a2a.config import A2AClientConfig

    agent = Agent(
        role="researcher",
        goal="test goal",
        backstory="test backstory",
        max_retry_limit=1,
        a2a=A2AClientConfig(endpoint="https://example.test/.well-known/agent.json"),
    )
    task = Task(description="delegate task", expected_output="output", agent=agent)
    attempts = 0

    def fail_once(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient failure")
        return "ok"

    method = (
        "_aexecute_without_timeout" if async_execution else "_execute_without_timeout"
    )
    fetch_target = (
        "crewai.a2a.wrapper._afetch_agent_cards_concurrently"
        if async_execution
        else "crewai.a2a.wrapper._fetch_agent_cards_concurrently"
    )
    with (
        patch(fetch_target, return_value=({}, {})) as fetch_mock,
        patch.object(Agent, method, side_effect=fail_once),
    ):
        result = (
            await agent.aexecute_task(task)
            if async_execution
            else agent.execute_task(task)
        )

    assert result == "ok"
    assert attempts == 2
    assert fetch_mock.call_count == 1
