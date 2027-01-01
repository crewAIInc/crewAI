"""Tests for reading the latest kickoff task outputs in the CLI."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from crewai_cli.task_outputs import load_task_outputs


def _write_rows(db_path: Path, rows: list[tuple[str, int, str, str | None]]) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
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
        for task_id, task_index, kickoff_id, topic in rows:
            conn.execute(
                """
                INSERT OR REPLACE INTO latest_kickoff_task_outputs
                (task_id, expected_output, output, task_index, inputs, was_replayed, kickoff_id)
                VALUES (?, 'out', ?, ?, ?, 0, ?)
                """,
                (
                    task_id,
                    json.dumps({"raw": f"{topic}-{task_index}"}),
                    task_index,
                    json.dumps({"topic": topic}),
                    kickoff_id,
                ),
            )
        conn.commit()


def test_load_task_outputs_returns_the_latest_run(tmp_path: Path) -> None:
    db_path = tmp_path / "latest_kickoff_task_outputs.db"
    _write_rows(
        db_path,
        [
            ("a0", 0, "run-a", "topic-A"),
            ("b0", 0, "run-b", "topic-B"),
            ("a1", 1, "run-a", "topic-A"),
            ("b1", 1, "run-b", "topic-B"),
        ],
    )

    outputs = load_task_outputs(str(db_path))

    assert [row["task_id"] for row in outputs] == ["b0", "b1"]
    assert [row["inputs"] for row in outputs] == [
        {"topic": "topic-B"},
        {"topic": "topic-B"},
    ]


def test_load_task_outputs_reads_a_table_without_kickoff_ids(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE latest_kickoff_task_outputs (
                task_id TEXT PRIMARY KEY,
                task_key TEXT,
                expected_output TEXT,
                output JSON,
                task_index INTEGER,
                inputs JSON,
                was_replayed BOOLEAN,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            INSERT INTO latest_kickoff_task_outputs
            (task_id, expected_output, output, task_index, inputs, was_replayed)
            VALUES ('t0', 'out', '{"raw": "old"}', 0, '{"topic": "old"}', 0)
            """
        )
        conn.commit()

    outputs = load_task_outputs(str(db_path))

    assert [row["task_id"] for row in outputs] == ["t0"]
    assert outputs[0]["output"] == {"raw": "old"}
