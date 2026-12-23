"""Structured DataPart results must not be dropped during extraction."""

from __future__ import annotations

import json

from a2a.types import Task, TaskState, TaskStatus
from crewai.a2a.task_helpers import extract_task_result_parts
from crewai.a2a.utils.task import _create_result_artifact


def test_data_part_artifact_result_is_extracted_as_json() -> None:
    artifact = _create_result_artifact({"answer": 42}, "t1")
    task = Task(
        id="t1",
        context_id="c1",
        status=TaskStatus(state=TaskState.completed),
        artifacts=[artifact],
        history=[],
    )

    parts = extract_task_result_parts(task)

    assert len(parts) == 1
    assert json.loads(parts[0]) == {"answer": 42}
