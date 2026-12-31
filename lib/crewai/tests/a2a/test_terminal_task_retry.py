"""Retrying after a terminal A2A task must start a new task in the same context."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
import uuid

from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    Message,
    Part,
    Role,
    TaskState,
    TextPart,
)
import pytest

from crewai import Agent, Task
from crewai.a2a.config import A2AClientConfig
from crewai.a2a.wrapper import _adelegate_to_a2a, _delegate_to_a2a


ENDPOINT = "http://test-endpoint.com/"
CONTEXT_ID = "ctx-11799"
TASK_ID = "task-terminal-11799"

TERMINAL_RETRY_STATES = (
    TaskState.failed,
    TaskState.canceled,
    TaskState.rejected,
)
NONTERMINAL_STATES = (
    TaskState.input_required,
    TaskState.auth_required,
)


def _agent_card() -> AgentCard:
    return AgentCard(
        name="Test",
        description="Test agent",
        url=ENDPOINT,
        version="1.0",
        capabilities=AgentCapabilities(),
        defaultInputModes=["text"],
        defaultOutputModes=["text"],
        skills=[AgentSkill(id="s", name="s", description="d", tags=["t"])],
    )


def _message(
    *,
    role: Role,
    text: str,
    task_id: str | None,
    context_id: str = CONTEXT_ID,
) -> Message:
    return Message(
        role=role,
        message_id=str(uuid.uuid4()),
        parts=[Part(root=TextPart(text=text))],
        context_id=context_id,
        task_id=task_id,
    )


def _history_with_task_id(task_id: str = TASK_ID) -> list[Message]:
    return [
        _message(role=Role.user, text="Please submit the claim.", task_id=None),
        _message(role=Role.agent, text="Remote reply", task_id=task_id),
    ]


def _retry_then_finish() -> Any:
    call_count = 0

    def original_fn(self: Agent, task: Task, context: str | None, tools: Any) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return json.dumps(
                {
                    "is_a2a": True,
                    "message": "Please retry the submission.",
                    "a2a_ids": [ENDPOINT],
                }
            )
        return json.dumps(
            {
                "is_a2a": False,
                "message": "Stopped after retry.",
                "a2a_ids": [],
            }
        )

    return original_fn


def _async_retry_then_finish() -> Any:
    sync_fn = _retry_then_finish()

    async def original_fn(
        self: Agent, task: Task, context: str | None, tools: Any
    ) -> str:
        return sync_fn(self, task, context, tools)

    return original_fn


def _agent_and_task() -> tuple[Agent, Task, AgentCard]:
    agent = Agent(
        role="coordinator",
        goal="delegate",
        backstory="test",
        a2a=A2AClientConfig(endpoint=ENDPOINT, max_turns=3),
    )
    task = Task(
        description="submit expense",
        expected_output="done",
        agent=agent,
        config={"context_id": CONTEXT_ID},
    )
    return agent, task, _agent_card()


class _AgentResponse:
    is_a2a = True
    message = "Please submit the claim."
    a2a_ids = [ENDPOINT]


def _result_for_status(status: TaskState, history: list[Message]) -> dict[str, Any]:
    if status == TaskState.completed:
        return {"status": status, "result": "Remote completed", "history": history}
    return {"status": status, "error": f"Remote {status.value}", "history": history}


def _run_sync_conversation(
    first_status: TaskState,
    history: list[Message] | None = None,
) -> list[dict[str, Any]]:
    agent, task, card = _agent_and_task()
    history = history if history is not None else _history_with_task_id()
    captured: list[dict[str, Any]] = []

    def mock_execute(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        if len(captured) == 1:
            return _result_for_status(first_status, history)
        return _result_for_status(TaskState.completed, history)

    with patch("crewai.a2a.wrapper.execute_a2a_delegation", side_effect=mock_execute):
        _delegate_to_a2a(
            self=agent,
            agent_response=_AgentResponse(),
            task=task,
            original_fn=_retry_then_finish(),
            context=None,
            tools=None,
            agent_cards={ENDPOINT: card},
            original_task_description="submit expense",
        )
    return captured


async def _run_async_conversation(
    first_status: TaskState,
    history: list[Message] | None = None,
) -> list[dict[str, Any]]:
    agent, task, card = _agent_and_task()
    history = history if history is not None else _history_with_task_id()
    captured: list[dict[str, Any]] = []

    async def mock_execute(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        if len(captured) == 1:
            return _result_for_status(first_status, history)
        return _result_for_status(TaskState.completed, history)

    with patch(
        "crewai.a2a.wrapper.aexecute_a2a_delegation",
        side_effect=mock_execute,
    ):
        await _adelegate_to_a2a(
            self=agent,
            agent_response=_AgentResponse(),
            task=task,
            original_fn=_async_retry_then_finish(),
            context=None,
            tools=None,
            agent_cards={ENDPOINT: card},
            original_task_description="submit expense",
        )
    return captured


@pytest.mark.parametrize("status", TERMINAL_RETRY_STATES)
def test_sync_retry_after_terminal_state_starts_new_task(status: TaskState) -> None:
    captured = _run_sync_conversation(status)

    assert len(captured) == 2
    assert captured[0]["task_id"] is None
    assert captured[1]["task_id"] is None
    assert captured[1]["context_id"] == CONTEXT_ID


@pytest.mark.parametrize("status", TERMINAL_RETRY_STATES)
@pytest.mark.asyncio
async def test_async_retry_after_terminal_state_starts_new_task(
    status: TaskState,
) -> None:
    captured = await _run_async_conversation(status)

    assert len(captured) == 2
    assert captured[0]["task_id"] is None
    assert captured[1]["task_id"] is None
    assert captured[1]["context_id"] == CONTEXT_ID


def test_sync_retry_after_completed_starts_new_task() -> None:
    captured = _run_sync_conversation(TaskState.completed)

    assert len(captured) == 2
    assert captured[1]["task_id"] is None
    assert captured[1]["context_id"] == CONTEXT_ID


@pytest.mark.asyncio
async def test_async_retry_after_completed_starts_new_task() -> None:
    captured = await _run_async_conversation(TaskState.completed)

    assert len(captured) == 2
    assert captured[1]["task_id"] is None
    assert captured[1]["context_id"] == CONTEXT_ID


@pytest.mark.parametrize("status", NONTERMINAL_STATES)
def test_sync_follow_up_keeps_task_id_for_nonterminal_state(status: TaskState) -> None:
    captured = _run_sync_conversation(status)

    assert len(captured) == 2
    assert captured[1]["task_id"] == TASK_ID
    assert captured[1]["context_id"] == CONTEXT_ID


@pytest.mark.parametrize("status", NONTERMINAL_STATES)
@pytest.mark.asyncio
async def test_async_follow_up_keeps_task_id_for_nonterminal_state(
    status: TaskState,
) -> None:
    captured = await _run_async_conversation(status)

    assert len(captured) == 2
    assert captured[1]["task_id"] == TASK_ID
    assert captured[1]["context_id"] == CONTEXT_ID


@pytest.mark.asyncio
async def test_follow_up_without_task_id_does_not_restore_terminal_task_from_history() -> (
    None
):
    """A new turn with no task ID must not reuse a finished task from history."""
    from crewai.a2a.utils.delegation import aexecute_a2a_delegation

    history = [
        _message(role=Role.user, text="Please submit the claim.", task_id=TASK_ID),
        _message(role=Role.agent, text="Task failed", task_id=TASK_ID),
    ]
    sent_task_ids: list[str | None] = []
    card = _agent_card()

    async def fake_execute(**kwargs: Any) -> dict[str, Any]:
        message = kwargs["message"]
        sent_task_ids.append(message.task_id)
        return {
            "status": TaskState.completed,
            "result": "retried",
            "history": history,
        }

    mock_client = MagicMock()
    client_cm = MagicMock()
    client_cm.__aenter__ = AsyncMock(return_value=mock_client)
    client_cm.__aexit__ = AsyncMock(return_value=None)

    with (
        patch(
            "crewai.a2a.utils.delegation._afetch_agent_card_cached",
            AsyncMock(return_value=card),
        ),
        patch(
            "crewai.a2a.utils.delegation._create_a2a_client",
            return_value=client_cm,
        ),
        patch(
            "crewai.a2a.updates.streaming.handler.StreamingHandler.execute",
            side_effect=fake_execute,
        ),
    ):
        await aexecute_a2a_delegation(
            endpoint=ENDPOINT,
            auth=None,
            timeout=5,
            task_description="Please retry the submission.",
            context_id=CONTEXT_ID,
            task_id=None,
            conversation_history=history,
        )

    assert sent_task_ids == [None]
