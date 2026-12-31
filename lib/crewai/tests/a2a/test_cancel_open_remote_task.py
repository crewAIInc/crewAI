"""A conversation that ends while the remote task is still open cancels it."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
import uuid

import pytest

from crewai import Agent, Task
from crewai.a2a.config import A2AConfig


try:
    from a2a.types import AgentCard, Message, Part, Role, TaskIdParams, TextPart

    A2A_SDK_INSTALLED = True
except ImportError:
    A2A_SDK_INSTALLED = False

pytestmark = pytest.mark.skipif(
    not A2A_SDK_INSTALLED, reason="Requires a2a-sdk to be installed"
)

ENDPOINT = "http://test-endpoint.com/"


class _Delegate:
    is_a2a = True
    message = "Submit my expense claim of 42"
    a2a_ids = [ENDPOINT]


def _agent_and_task(max_turns: int = 3) -> tuple[Agent, Task]:
    agent = Agent(
        role="manager",
        goal="coordinate",
        backstory="test",
        a2a=A2AConfig(endpoint=ENDPOINT, max_turns=max_turns),
    )
    return agent, Task(description="test", expected_output="test", agent=agent)


def _card() -> MagicMock:
    card = MagicMock()
    card.name = "Expenses"
    card.url = ENDPOINT
    card.model_dump.return_value = {"name": "Expenses", "url": ENDPOINT}
    return card


def _result(status: str, task_id: str = "remote-task") -> dict[str, Any]:
    reply = Message(
        role=Role.agent,
        message_id=str(uuid.uuid4()),
        parts=[Part(root=TextPart(text="Which currency?"))],
        task_id=task_id,
        context_id="ctx",
    )
    return {"status": status, "result": "Which currency?", "history": [reply]}


def _answer_locally(*_: Any) -> str:
    return '{"is_a2a": false, "message": "Submitted in USD", "a2a_ids": []}'


def _ask_again(*_: Any) -> str:
    return f'{{"is_a2a": true, "message": "USD", "a2a_ids": ["{ENDPOINT}"]}}'


def _delegate(original_fn: Any, *results: dict[str, Any], max_turns: int = 3):
    from crewai.a2a.wrapper import _delegate_to_a2a

    agent, task = _agent_and_task(max_turns)
    with (
        patch(
            "crewai.a2a.wrapper.execute_a2a_delegation", side_effect=list(results)
        ),
        patch("crewai.a2a.wrapper.cancel_a2a_task") as cancel,
    ):
        output = _delegate_to_a2a(
            self=agent,
            agent_response=_Delegate(),
            task=task,
            original_fn=original_fn,
            context=None,
            tools=None,
            agent_cards={ENDPOINT: _card()},
            original_task_description="test",
        )
    return output, cancel


def test_answering_locally_cancels_a_task_waiting_for_input() -> None:
    output, cancel = _delegate(_answer_locally, _result("input-required"))

    assert output == "Submitted in USD"
    cancel.assert_called_once()
    assert cancel.call_args.kwargs["task_id"] == "remote-task"
    assert cancel.call_args.kwargs["endpoint"] == ENDPOINT


def test_running_out_of_turns_cancels_a_task_waiting_for_input() -> None:
    _, cancel = _delegate(
        _ask_again,
        _result("input-required"),
        _result("input-required"),
        max_turns=2,
    )

    cancel.assert_called_once()
    assert cancel.call_args.kwargs["task_id"] == "remote-task"


def test_a_completed_task_is_not_cancelled() -> None:
    output, cancel = _delegate(_answer_locally, _result("completed"))

    assert output == "Submitted in USD"
    cancel.assert_not_called()


def test_a_failed_task_is_not_cancelled() -> None:
    _, cancel = _delegate(_answer_locally, _result("failed"))

    cancel.assert_not_called()


def test_a_task_that_completes_on_a_later_turn_is_not_cancelled() -> None:
    replies = iter([_ask_again(), _answer_locally()])

    output, cancel = _delegate(
        lambda *_: next(replies), _result("input-required"), _result("completed")
    )

    assert output == "Submitted in USD"
    cancel.assert_not_called()


@pytest.mark.asyncio
async def test_async_delegation_cancels_a_task_waiting_for_input() -> None:
    from crewai.a2a.wrapper import _adelegate_to_a2a

    async def answer_locally(*_: Any) -> str:
        return _answer_locally()

    agent, task = _agent_and_task()
    with (
        patch(
            "crewai.a2a.wrapper.aexecute_a2a_delegation",
            AsyncMock(return_value=_result("input-required")),
        ),
        patch("crewai.a2a.wrapper.acancel_a2a_task", AsyncMock()) as cancel,
    ):
        output = await _adelegate_to_a2a(
            self=agent,
            agent_response=_Delegate(),
            task=task,
            original_fn=answer_locally,
            context=None,
            tools=None,
            agent_cards={ENDPOINT: _card()},
            original_task_description="test",
        )

    assert output == "Submitted in USD"
    cancel.assert_awaited_once()
    assert cancel.await_args.kwargs["task_id"] == "remote-task"


def _real_card() -> AgentCard:
    return AgentCard(
        name="Expenses",
        description="Expense claims",
        url=ENDPOINT,
        version="1.0",
        capabilities={},
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[],
    )


@pytest.mark.asyncio
async def test_acancel_a2a_task_sends_tasks_cancel() -> None:
    from crewai.a2a.utils import delegation

    client = MagicMock()
    client.cancel_task = AsyncMock()

    @asynccontextmanager
    async def fake_client(**_: Any):
        yield client

    with (
        patch.object(
            delegation,
            "_afetch_agent_card_cached",
            AsyncMock(return_value=_real_card()),
        ),
        patch.object(delegation, "_create_a2a_client", fake_client),
    ):
        accepted = await delegation.acancel_a2a_task(
            endpoint=ENDPOINT, auth=None, timeout=5, task_id="remote-task"
        )

    assert accepted is True
    client.cancel_task.assert_awaited_once_with(TaskIdParams(id="remote-task"))


@pytest.mark.asyncio
async def test_acancel_a2a_task_logs_instead_of_raising() -> None:
    from crewai.a2a.utils import delegation

    with patch.object(
        delegation,
        "_afetch_agent_card_cached",
        AsyncMock(side_effect=ConnectionError("agent is down")),
    ):
        accepted = await delegation.acancel_a2a_task(
            endpoint=ENDPOINT, auth=None, timeout=5, task_id="remote-task"
        )

    assert accepted is False
