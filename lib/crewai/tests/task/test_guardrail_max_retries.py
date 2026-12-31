"""Negative guardrail_max_retries must be rejected: on Task it silently
skipped the guardrail entirely (range(max_retries + 1) was empty)."""

from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from crewai import Agent, Task
from crewai.lite_agent import LiteAgent
from crewai.tasks.task_output import TaskOutput


def _agent() -> MagicMock:
    agent = MagicMock()
    agent.role = "r"
    agent.verbose = False
    agent.last_messages = []
    return agent


@pytest.mark.parametrize("value", [-1, -2])
def test_task_rejects_negative_guardrail_max_retries(value: int) -> None:
    with pytest.raises(ValidationError):
        Task(description="d", expected_output="e", guardrail_max_retries=value)


def test_task_rejects_negative_deprecated_max_retries() -> None:
    with pytest.raises(ValidationError):
        Task(description="d", expected_output="e", max_retries=-1)


@pytest.mark.parametrize("value", [-1, -2])
def test_agent_rejects_negative_guardrail_max_retries(value: int) -> None:
    with pytest.raises(ValidationError):
        Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini", guardrail_max_retries=value)


@pytest.mark.parametrize("value", [-1, -2])
def test_lite_agent_rejects_negative_guardrail_max_retries(value: int) -> None:
    with pytest.raises(ValidationError):
        LiteAgent(role="r", goal="g", backstory="b", llm="gpt-4o-mini", guardrail_max_retries=value)


def test_zero_guardrail_max_retries_still_runs_guardrail_once() -> None:
    agent = _agent()
    task = Task(description="d", expected_output="e", guardrail_max_retries=0)
    calls: list[int] = []

    def guardrail(_output: TaskOutput) -> tuple[bool, str]:
        calls.append(1)
        return (False, "nope")

    with pytest.raises(Exception, match="after 0 retries"):
        task._invoke_guardrail_function(
            TaskOutput(description="d", raw="bad", agent="r"),
            agent,
            [],
            guardrail,
        )
    assert calls == [1]
