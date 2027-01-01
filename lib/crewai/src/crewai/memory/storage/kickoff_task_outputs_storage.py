from contextlib import closing
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any

from crewai_core.lock_store import lock as store_lock
from crewai_core.paths import db_storage_path

from crewai.task import Task
from crewai.utilities.crew_json_encoder import CrewJSONEncoder
from crewai.utilities.errors import DatabaseError, DatabaseOperationError


logger = logging.getLogger(__name__)


class _UnsetType:
    """Sentinel for an argument that was not given."""


_UNSET = _UnsetType()


class KickoffTaskOutputsSQLiteStorage:
    """
    An updated SQLite storage class for kickoff task outputs storage.

    Rows carry the ``kickoff_id`` of the run that wrote them, so overlapping
    kickoffs write separate runs into the same table. Reads and deletes can be
    scoped to one run; a bare :meth:`load` returns the rows of the most
    recently written run. Once a run stores its last task row
    (``is_last_task``) it replaces the rows of every other finished run, so the
    table holds the kickoff that finished last plus any kickoff still in
    progress.
    """

    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            db_path = str(Path(db_storage_path()) / "latest_kickoff_task_outputs.db")
        self.db_path = db_path
        self._lock_name = f"sqlite:{os.path.realpath(self.db_path)}"
        self._initialize_db()

    def _initialize_db(self) -> None:
        """Initialize the SQLite database and create the latest_kickoff_task_outputs table.

        This method sets up the database schema for storing task outputs. It creates
        a table with columns for task_id, task_key, expected_output, output (as
        JSON), task_index, inputs (as JSON), was_replayed flag, timestamp,
        kickoff_id and is_last_task.

        Raises:
            DatabaseOperationError: If database initialization fails due to SQLite errors.
        """
        try:
            with store_lock(self._lock_name):
                with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
                    conn.execute("PRAGMA journal_mode=WAL")
                    cursor = conn.cursor()
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS latest_kickoff_task_outputs (
                            task_id TEXT PRIMARY KEY,
                            task_key TEXT,
                            expected_output TEXT,
                            output JSON,
                            task_index INTEGER,
                            inputs JSON,
                            was_replayed BOOLEAN,
                            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                            kickoff_id TEXT,
                            is_last_task BOOLEAN DEFAULT 0
                        )
                    """
                    )
                    columns = {
                        row[1]
                        for row in cursor.execute(
                            "PRAGMA table_info(latest_kickoff_task_outputs)"
                        )
                    }
                    if "task_key" not in columns:
                        cursor.execute(
                            "ALTER TABLE latest_kickoff_task_outputs ADD COLUMN task_key TEXT"
                        )
                    if "kickoff_id" not in columns:
                        cursor.execute(
                            "ALTER TABLE latest_kickoff_task_outputs ADD COLUMN kickoff_id TEXT"
                        )
                    if "is_last_task" not in columns:
                        cursor.execute(
                            "ALTER TABLE latest_kickoff_task_outputs ADD COLUMN is_last_task BOOLEAN DEFAULT 0"
                        )

                    conn.commit()
        except sqlite3.Error as e:
            error_msg = DatabaseError.format_error(DatabaseError.INIT_ERROR, e)
            logger.error(error_msg)
            raise DatabaseOperationError(error_msg, e) from e

    def add(
        self,
        task: Task,
        output: dict[str, Any],
        task_index: int,
        was_replayed: bool = False,
        inputs: dict[str, Any] | None = None,
        kickoff_id: str | None = None,
        is_last_task: bool = False,
    ) -> None:
        """Add a new task output record to the database.

        Args:
            task: The Task object containing task details.
            output: Dictionary containing the task's output data.
            task_index: Integer index of the task in the sequence.
            was_replayed: Boolean indicating if this was a replay execution.
            inputs: Dictionary of input parameters used for the task.
            kickoff_id: Id of the kickoff run that produced the output.
            is_last_task: Whether this is the run's last task, which marks the
                run as finished and prunes other finished runs.

        Raises:
            DatabaseOperationError: If saving the task output fails due to SQLite errors.
        """
        inputs = inputs or {}
        try:
            with store_lock(self._lock_name):
                with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
                    conn.execute("BEGIN TRANSACTION")
                    cursor = conn.cursor()
                    cursor.execute(
                        """
                    INSERT OR REPLACE INTO latest_kickoff_task_outputs
                    (task_id, task_key, expected_output, output, task_index, inputs, was_replayed, kickoff_id, is_last_task)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                        (
                            str(task.id),
                            task.key,
                            task.expected_output,
                            json.dumps(output, cls=CrewJSONEncoder),
                            task_index,
                            json.dumps(inputs, cls=CrewJSONEncoder),
                            was_replayed,
                            kickoff_id,
                            is_last_task,
                        ),
                    )
                    if is_last_task:
                        self._prune_finished_runs(cursor, kickoff_id)
                    conn.commit()
        except sqlite3.Error as e:
            error_msg = DatabaseError.format_error(DatabaseError.SAVE_ERROR, e)
            logger.error(error_msg)
            raise DatabaseOperationError(error_msg, e) from e

    def update(
        self,
        task_index: int,
        kickoff_id: str | None | _UnsetType = _UNSET,
        *,
        is_last_task: bool = False,
        **kwargs: Any,
    ) -> None:
        """Update an existing task output record in the database.

        Updates fields of a task output record identified by task_index, scoped
        to ``kickoff_id`` when it is given so a row of another run sharing the
        same task_index is left alone. The fields to update are provided as
        keyword arguments.

        Args:
            task_index: Integer index of the task to update.
            kickoff_id: Only update the row of this kickoff run. When omitted,
                every row with this task_index is updated.
            is_last_task: Mark the updated row as the run's last task, which
                marks the run as finished and prunes other finished runs.
            **kwargs: Arbitrary keyword arguments representing fields to update.
                     Values that are dictionaries will be JSON encoded.

        Raises:
            DatabaseOperationError: If updating the task output fails due to SQLite errors.
        """
        try:
            with store_lock(self._lock_name):
                with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
                    conn.execute("BEGIN TRANSACTION")
                    cursor = conn.cursor()

                    fields = []
                    values = []
                    for key, value in kwargs.items():
                        fields.append(f"{key} = ?")
                        values.append(
                            json.dumps(value, cls=CrewJSONEncoder)
                            if isinstance(value, dict)
                            else value
                        )
                    if is_last_task:
                        fields.append("is_last_task = ?")
                        values.append(1)

                    query = f"UPDATE latest_kickoff_task_outputs SET {', '.join(fields)} WHERE task_index = ?"  # nosec # noqa: S608
                    values.append(task_index)
                    scope: str | None = None
                    if not isinstance(kickoff_id, _UnsetType):
                        scope = kickoff_id
                        query += " AND kickoff_id IS ?"
                        values.append(kickoff_id)

                    cursor.execute(query, tuple(values))
                    updated = cursor.rowcount
                    if is_last_task and scope is not None:
                        self._prune_finished_runs(cursor, scope)
                    conn.commit()

                    if updated == 0:
                        logger.warning(
                            f"No row found with task_index {task_index}. No update performed."
                        )
        except sqlite3.Error as e:
            error_msg = DatabaseError.format_error(DatabaseError.UPDATE_ERROR, e)
            logger.error(error_msg)
            raise DatabaseOperationError(error_msg, e) from e

    @staticmethod
    def _prune_finished_runs(cursor: sqlite3.Cursor, kickoff_id: str | None) -> None:
        """Delete the rows of finished kickoffs other than ``kickoff_id``.

        A kickoff counts as finished once its last task row is stored. Runs
        that have not stored their last row yet are still in progress and are
        kept, so overlapping kickoffs never delete each other's live rows.
        """
        cursor.execute(
            """
            DELETE FROM latest_kickoff_task_outputs
            WHERE kickoff_id IS NOT ?
              AND kickoff_id IN (
                  SELECT kickoff_id FROM latest_kickoff_task_outputs
                  WHERE is_last_task = 1
              )
            """,
            (kickoff_id,),
        )

    def load(
        self, kickoff_id: str | None | _UnsetType = _UNSET
    ) -> list[dict[str, Any]]:
        """Load task output records from the database.

        Args:
            kickoff_id: Only rows of this kickoff run. When omitted, the rows
                of the most recently written run are returned.

        Returns:
            List of dictionaries containing task output records, ordered by task_index.
            Each dictionary contains: task_id, expected_output, output, task_index,
            inputs, was_replayed, and timestamp.

        Raises:
            DatabaseOperationError: If loading task outputs fails due to SQLite errors.
        """
        try:
            with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
                cursor = conn.cursor()
                if isinstance(kickoff_id, _UnsetType):
                    latest = cursor.execute(
                        """
                        SELECT kickoff_id FROM latest_kickoff_task_outputs
                        ORDER BY rowid DESC LIMIT 1
                        """
                    ).fetchone()
                    if latest is None:
                        return []
                    kickoff_id = latest[0]

                cursor.execute(
                    """
                    SELECT task_id, task_key, expected_output, output, task_index, inputs, was_replayed, timestamp, kickoff_id
                    FROM latest_kickoff_task_outputs
                    WHERE kickoff_id IS ?
                    ORDER BY task_index
                    """,
                    (kickoff_id,),
                )

                rows = cursor.fetchall()
                results = []
                for row in rows:
                    result = {
                        "task_id": row[0],
                        "task_key": row[1],
                        "expected_output": row[2],
                        "output": json.loads(row[3]),
                        "task_index": row[4],
                        "inputs": json.loads(row[5]),
                        "was_replayed": row[6],
                        "timestamp": row[7],
                        "kickoff_id": row[8],
                    }
                    results.append(result)

                return results

        except sqlite3.Error as e:
            error_msg = DatabaseError.format_error(DatabaseError.LOAD_ERROR, e)
            logger.error(error_msg)
            raise DatabaseOperationError(error_msg, e) from e

    def delete_kickoff(self, kickoff_id: str | None) -> None:
        """Delete the task output records of one kickoff run.

        Args:
            kickoff_id: Id of the kickoff run to delete; None deletes rows
                written before runs were tagged.

        Raises:
            DatabaseOperationError: If deleting task outputs fails due to SQLite errors.
        """
        try:
            with store_lock(self._lock_name):
                with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
                    conn.execute("BEGIN TRANSACTION")
                    cursor = conn.cursor()
                    cursor.execute(
                        "DELETE FROM latest_kickoff_task_outputs WHERE kickoff_id IS ?",
                        (kickoff_id,),
                    )
                    conn.commit()
        except sqlite3.Error as e:
            error_msg = DatabaseError.format_error(DatabaseError.DELETE_ERROR, e)
            logger.error(error_msg)
            raise DatabaseOperationError(error_msg, e) from e

    def delete_all(self) -> None:
        """Delete all task output records from the database.

        This method removes all records from the latest_kickoff_task_outputs table.
        Use with caution as this operation cannot be undone.

        Raises:
            DatabaseOperationError: If deleting task outputs fails due to SQLite errors.
        """
        try:
            with store_lock(self._lock_name):
                with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
                    conn.execute("BEGIN TRANSACTION")
                    cursor = conn.cursor()
                    cursor.execute("DELETE FROM latest_kickoff_task_outputs")
                    conn.commit()
        except sqlite3.Error as e:
            error_msg = DatabaseError.format_error(DatabaseError.DELETE_ERROR, e)
            logger.error(error_msg)
            raise DatabaseOperationError(error_msg, e) from e
