"""Tests for A2A task result extraction."""

from __future__ import annotations

from a2a.types import Message, Part, Role, Task as A2ATask, TaskState, TaskStatus, TextPart
from a2a.utils import new_agent_text_message, new_text_artifact
from crewai.a2a.task_helpers import extract_task_result_parts


def _user_message(text: str) -> Message:
    return Message(
        role=Role.user,
        message_id="m0",
        parts=[Part(root=TextPart(text=text))],
        context_id="c1",
        task_id="t1",
    )


def test_result_in_history_and_artifact_is_not_duplicated() -> None:
    """CrewAI's own A2A server enqueues the result in both the agent
    history message and a result artifact; extraction must return it once.
    """
    result = "The answer is 42."
    task = A2ATask(
        id="t1",
        context_id="c1",
        status=TaskStatus(state=TaskState.completed),
        artifacts=[new_text_artifact("result_t1", result)],
        history=[_user_message("q?"), new_agent_text_message(result, "c1", "t1")],
    )

    assert extract_task_result_parts(task) == [result]


def test_distinct_artifact_text_is_kept() -> None:
    task = A2ATask(
        id="t1",
        context_id="c1",
        status=TaskStatus(state=TaskState.completed),
        artifacts=[new_text_artifact("result_t1", "artifact detail")],
        history=[new_agent_text_message("summary", "c1", "t1")],
    )

    assert extract_task_result_parts(task) == ["summary", "artifact detail"]


def test_artifact_only_result_is_returned() -> None:
    task = A2ATask(
        id="t1",
        context_id="c1",
        status=TaskStatus(state=TaskState.completed),
        artifacts=[new_text_artifact("result_t1", "only artifact")],
        history=[_user_message("q?")],
    )

    assert extract_task_result_parts(task) == ["only artifact"]


def test_duplicate_artifact_text_is_kept_once() -> None:
    """Two artifacts carrying the same text must not duplicate the result,
    even when neither copy appeared in the history/status message."""
    task = A2ATask(
        id="t1",
        context_id="c1",
        status=TaskStatus(state=TaskState.completed),
        artifacts=[
            new_text_artifact("result_t1", "same text"),
            new_text_artifact("result_t1_copy", "same text"),
        ],
        history=[_user_message("q?")],
    )

    assert extract_task_result_parts(task) == ["same text"]
