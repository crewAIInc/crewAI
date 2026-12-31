"""Regression test for list_tasks(history_length=0)."""

from a2a.types import Task as A2ATask
from a2a.types import TaskState, TaskStatus
from a2a.utils import new_agent_text_message

from crewai.a2a.utils.task import list_tasks


def _task(task_id: str, *messages: str) -> A2ATask:
    return A2ATask(
        id=task_id,
        context_id="ctx",
        status=TaskStatus(state=TaskState.completed),
        history=[
            new_agent_text_message(message, "ctx", task_id) for message in messages
        ],
    )


def test_history_length_zero_returns_no_history() -> None:
    page, _, _ = list_tasks([_task("t1", "first", "second")], history_length=0)

    assert page[0].history == []


def test_history_length_none_keeps_full_history() -> None:
    page, _, _ = list_tasks([_task("t1", "first", "second")], history_length=None)

    assert len(page[0].history) == 2


def test_history_length_one_keeps_last_message() -> None:
    page, _, _ = list_tasks([_task("t1", "first", "second")], history_length=1)

    assert len(page[0].history) == 1
