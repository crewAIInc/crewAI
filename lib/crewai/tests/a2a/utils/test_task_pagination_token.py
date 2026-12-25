"""Regression tests for the list_tasks next-page token."""

from a2a.types import Task as A2ATask
from a2a.types import TaskState, TaskStatus

from crewai.a2a.utils.task import list_tasks


def _task(task_id: str) -> A2ATask:
    return A2ATask(
        id=task_id,
        context_id="ctx",
        status=TaskStatus(state=TaskState.completed),
    )


def test_last_full_page_has_no_next_token() -> None:
    tasks = [_task("t1"), _task("t2")]

    page, next_token, total = list_tasks(tasks, page_size=2)

    assert len(page) == 2
    assert total == 2
    assert next_token is None


def test_token_still_advances_when_more_tasks_remain() -> None:
    tasks = [_task("t1"), _task("t2"), _task("t3")]

    page, next_token, total = list_tasks(tasks, page_size=2)

    assert len(page) == 2
    assert total == 3
    assert next_token is not None

    remaining, final_token, _ = list_tasks(tasks, page_size=2, page_token=next_token)
    assert [task.id for task in remaining] == ["t3"]
    assert final_token is None
