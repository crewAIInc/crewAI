"""The final A2A conversation event says why the conversation ended and where the remote task stands."""

import asyncio
from unittest.mock import MagicMock
import json

from a2a.types import Message, Part, Role, TaskState, TextPart
import pytest

from crewai import Agent, Task
from crewai.a2a import wrapper
from crewai.a2a.config import A2AClientConfig
from crewai.a2a.task_helpers import TaskStateResult
from crewai.a2a.utils.response_model import get_a2a_agents_and_response_model
from crewai.events.types.a2a_events import A2AConversationCompletedEvent

ENDPOINT = "http://remote.test/.well-known/agent-card.json"
QUESTION = "I still need the invoice type (ordinary or special VAT invoice). Which one is it?"
FIRST_REQUEST = "Please submit my claim"


def remote_reply(sent: str, state: TaskState, text: str) -> TaskStateResult:
    """What one turn of execute_a2a_delegation returns: the task state and the remote's message."""
    reply: TaskStateResult = {
        "status": state,
        "history": [
            Message(
                role=Role.user,
                parts=[Part(root=TextPart(text=sent))],
                message_id="user-1",
                context_id="ctx-1",
                task_id="task-1",
            ),
            Message(
                role=Role.agent,
                parts=[Part(root=TextPart(text=text))],
                message_id="agent-1",
                context_id="ctx-1",
                task_id="task-1",
            ),
        ],
    }
    if state == TaskState.completed:
        reply["result"] = text
    else:
        reply["error"] = text
    return reply


def model_answer(is_a2a: bool, message: str) -> str:
    """What the model returns for one turn."""
    return json.dumps(
        {"a2a_ids": [ENDPOINT] if is_a2a else [], "message": message, "is_a2a": is_a2a}
    )


def run_conversation(
    mode, monkeypatch, remote_replies, model_answers, *, max_turns=2, trust=False
):
    """Run one delegation through the real turn loop with a scripted remote and model.

    Returns the delegation result, the A2AConversationCompletedEvent objects emitted,
    and the requests sent to the remote, in order.
    """
    agent = Agent(
        role="Assistant",
        goal="Help",
        backstory="Helpful",
        llm="gpt-4o-mini",
        a2a=[
            A2AClientConfig(
                endpoint=ENDPOINT,
                max_turns=max_turns,
                trust_remote_completion_status=trust,
            )
        ],
    )
    task = Task(description="Submit the claim", expected_output="x", agent=agent)
    _, response_model = get_a2a_agents_and_response_model(agent.a2a)
    delegation = response_model(
        a2a_ids=(ENDPOINT,), message=FIRST_REQUEST, is_a2a=True
    )
    sent = []
    replies = iter(remote_replies)
    answers = iter(model_answers)

    def fake_delegation(**kwargs):
        sent.append(kwargs["task_description"])
        state, text = next(replies)
        return remote_reply(kwargs["task_description"], state, text)

    async def afake_delegation(**kwargs):
        return fake_delegation(**kwargs)

    def fake_model(self, task, context, tools):
        return next(answers)

    async def afake_model(self, task, context, tools):
        return next(answers)

    bus = MagicMock()
    monkeypatch.setattr(wrapper, "crewai_event_bus", bus)
    if mode == "sync":
        monkeypatch.setattr(wrapper, "execute_a2a_delegation", fake_delegation)
        result = wrapper._delegate_to_a2a(agent, delegation, task, fake_model, None, None)
    else:
        monkeypatch.setattr(wrapper, "aexecute_a2a_delegation", afake_delegation)
        result = asyncio.run(
            wrapper._adelegate_to_a2a(agent, delegation, task, afake_model, None, None)
        )
    events = [
        call.args[1]
        for call in bus.emit.call_args_list
        if isinstance(call.args[1], A2AConversationCompletedEvent)
    ]
    return result, events, sent


def completion_events(bus):
    return [
        call.args[1]
        for call in bus.emit.call_args_list
        if isinstance(call.args[1], A2AConversationCompletedEvent)
    ]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_turn_limit_reports_pending_remote_task(monkeypatch, mode):
    """The model asks for another turn after the last allowed one: nothing is sent and the event says so."""
    result, events, sent = run_conversation(
        mode,
        monkeypatch,
        remote_replies=[(TaskState.input_required, QUESTION)] * 2,
        model_answers=[
            model_answer(True, "The cost center is CC-2210."),
            model_answer(True, "The project code is PRJ-7731."),
        ],
        max_turns=2,
    )

    assert sent == [FIRST_REQUEST, "The cost center is CC-2210."]
    assert result == QUESTION
    (event,) = events
    assert event.status == "completed"
    assert event.stop_reason == "max_turns"
    assert event.last_task_state == "input-required"
    assert event.last_remote_message == QUESTION
    assert event.final_result == QUESTION
    assert event.total_turns == 2


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_model_finishes_with_remote_task_still_waiting(monkeypatch, mode):
    """The model ends the conversation: its summary is the result, the pending question is kept apart."""
    summary = "The claim was not submitted: the invoice type is still needed."
    result, events, _ = run_conversation(
        mode,
        monkeypatch,
        remote_replies=[(TaskState.input_required, QUESTION)],
        model_answers=[model_answer(False, summary)],
    )

    assert result == summary
    (event,) = events
    assert event.status == "completed"
    assert event.stop_reason == "model_finished"
    assert event.last_task_state == "input-required"
    assert event.last_remote_message == QUESTION
    assert event.final_result == summary


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_model_finishes_after_remote_failure(monkeypatch, mode):
    """A remote failure that the model reports in its own words is still visible as a failed remote task."""
    failure = "Reaching an unexpected state"
    result, events, _ = run_conversation(
        mode,
        monkeypatch,
        remote_replies=[(TaskState.failed, failure)],
        model_answers=[model_answer(False, "The expense service failed.")],
    )

    assert result == "The expense service failed."
    (event,) = events
    assert event.stop_reason == "model_finished"
    assert event.last_task_state == "failed"
    assert event.last_remote_message == failure


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_trusted_remote_completion(monkeypatch, mode):
    """A completed remote task whose result is trusted keeps reporting a completed task."""
    result, events, _ = run_conversation(
        mode,
        monkeypatch,
        remote_replies=[(TaskState.completed, "Expense claim submitted.")],
        model_answers=[],
        trust=True,
    )

    assert result == "Expense claim submitted."
    (event,) = events
    assert event.status == "completed"
    assert event.stop_reason == "remote_completed"
    assert event.last_task_state == "completed"
    assert event.last_remote_message == "Expense claim submitted."


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_model_finishes_after_untrusted_remote_completion(monkeypatch, mode):
    """A completed remote task whose result is not trusted: the model wraps up, the state stays completed."""
    result, events, _ = run_conversation(
        mode,
        monkeypatch,
        remote_replies=[(TaskState.completed, "Expense claim submitted.")],
        model_answers=[model_answer(False, "The expense agent submitted the claim.")],
        trust=False,
    )

    assert result == "The expense agent submitted the claim."
    (event,) = events
    assert event.stop_reason == "model_finished"
    assert event.last_task_state == "completed"
    assert event.last_remote_message == "Expense claim submitted."


def test_turn_limit_without_remote_message_fails(monkeypatch):
    """Without any remote message the turn limit is still an error, now with the remote state attached."""
    bus = MagicMock()
    monkeypatch.setattr(wrapper, "crewai_event_bus", bus)

    with pytest.raises(Exception, match="exceeded maximum turns"):
        wrapper._handle_max_turns_exceeded(
            [], max_turns=3, last_task_state=TaskState.input_required
        )

    (event,) = completion_events(bus)
    assert event.status == "failed"
    assert event.stop_reason == "max_turns"
    assert event.last_task_state == "input-required"
    assert event.error == "Conversation exceeded maximum turns (3)"


def test_delegation_failure_keeps_remote_state(monkeypatch):
    bus = MagicMock()
    monkeypatch.setattr(wrapper, "crewai_event_bus", bus)

    wrapper._emit_delegation_failed(
        "Reaching an unexpected state",
        0,
        None,
        None,
        ENDPOINT,
        "Expense Agent",
        None,
        last_task_state=TaskState.failed,
        last_remote_message="Reaching an unexpected state",
    )

    (event,) = completion_events(bus)
    assert event.status == "failed"
    assert event.stop_reason == "error"
    assert event.last_task_state == "failed"
    assert event.last_remote_message == "Reaching an unexpected state"


def test_completion_event_without_remote_details_still_valid():
    """Listeners built before these fields existed keep receiving a valid event."""
    event = A2AConversationCompletedEvent(
        status="completed", final_result="Done", error=None, total_turns=1
    )

    assert event.stop_reason is None
    assert event.last_task_state is None
    assert event.last_remote_message is None
