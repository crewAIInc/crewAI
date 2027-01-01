"""Task output storage handler for managing task execution results.

This module provides functionality for storing and retrieving task outputs
from persistent storage, supporting replay and audit capabilities.
"""

from typing import Any
from uuid import uuid4

from crewai.memory.storage.kickoff_task_outputs_storage import (
    KickoffTaskOutputsSQLiteStorage,
)
from crewai.task import Task


class TaskOutputStorageHandler:
    """Manages storage and retrieval of task outputs.

    This handler provides an interface to persist and retrieve task execution
    results, supporting features like replay and audit trails.

    Attributes:
        storage: The underlying SQLite storage implementation.
    """

    def __init__(self) -> None:
        """Initialize the task output storage handler."""
        self.storage = KickoffTaskOutputsSQLiteStorage()
        self._kickoff_id: str | None = None
        self._task_count: int | None = None

    def start_kickoff(self, task_count: int | None = None) -> str:
        """Start a new kickoff run and return its id.

        Args:
            task_count: Number of tasks the kickoff runs, so that its last
                task row marks the run as finished.

        Rows written from now on are tagged with the new id. Rows this
        handler's previous run stored are removed; rows of other kickoffs,
        including ones still running, are left alone.
        """
        previous = self._kickoff_id
        self._kickoff_id = str(uuid4())
        self._task_count = task_count
        if previous is not None:
            self.storage.delete_kickoff(previous)
        return self._kickoff_id

    def update(self, task_index: int, log: dict[str, Any]) -> None:
        """Update an existing task output in storage.

        Args:
            task_index: The index of the task to update.
            log: Dictionary containing task execution details.

        Raises:
            ValueError: If no saved outputs exist.
        """
        saved_outputs = self.load()
        if saved_outputs is None:
            raise ValueError("Logs cannot be None")

        is_last_task = (
            self._task_count is not None and task_index >= self._task_count - 1
        )
        if log.get("was_replayed", False):
            replayed = {
                "task_id": str(log["task"].id),
                "task_key": log["task"].key,
                "expected_output": log["task"].expected_output,
                "output": log["output"],
                "was_replayed": log["was_replayed"],
                "inputs": log["inputs"],
            }
            self.storage.update(
                task_index,
                self._kickoff_id,
                is_last_task=is_last_task,
                **replayed,
            )
        else:
            self.storage.add(
                **log,
                kickoff_id=self._kickoff_id,
                is_last_task=is_last_task,
            )

    def add(
        self,
        task: Task,
        output: dict[str, Any],
        task_index: int,
        inputs: dict[str, Any] | None = None,
        was_replayed: bool = False,
    ) -> None:
        """Add a new task output to storage.

        Args:
            task: The task that was executed.
            output: The output produced by the task.
            task_index: The position of the task in execution sequence.
            inputs: Optional input parameters for the task.
            was_replayed: Whether this is a replayed execution.
        """
        inputs = inputs or {}
        self.storage.add(
            task,
            output,
            task_index,
            was_replayed,
            inputs,
            kickoff_id=self._kickoff_id,
        )

    def reset(self) -> None:
        """Clear all stored task outputs."""
        self.storage.delete_all()
        self._kickoff_id = None
        self._task_count = None

    def load(self) -> list[dict[str, Any]] | None:
        """Load stored task outputs.

        Returns the rows of this handler's kickoff run when it has rows in the
        table, otherwise the rows of the most recently written run. Rows of a
        different run are never mixed in. When this handler has no run yet
        (for example a freshly built crew replaying a stored task), it adopts
        the loaded run so the replay's updates land in that run.

        Returns:
            List of task output dictionaries, or None if no outputs exist.
        """
        if self._kickoff_id is not None:
            rows = self.storage.load(self._kickoff_id)
            if rows:
                return rows
        rows = self.storage.load()
        if rows and self._kickoff_id is None:
            self._kickoff_id = rows[0]["kickoff_id"]
        return rows
