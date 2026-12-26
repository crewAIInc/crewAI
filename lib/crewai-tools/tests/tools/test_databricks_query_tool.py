"""Tests for the Databricks SQL query tool."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from crewai_tools.tools.databricks_query_tool.databricks_query_tool import (
    DatabricksQueryTool,
)


SCHEMA_COLUMNS = ["alpha", "beta", "gamma", "delta", "epsilon"]


class _FakeStatementExecution:
    def __init__(self, result: Any, chunks: dict[int, Any] | None = None) -> None:
        self._result = result
        self._chunks = chunks or {}
        self.chunk_requests: list[tuple[str, int]] = []

    def execute_statement(self, **kwargs: Any) -> Any:
        return SimpleNamespace(statement_id="statement-1")

    def get_statement(self, statement_id: str) -> Any:
        return self._result

    def get_statement_result_chunk_n(
        self, statement_id: str, chunk_index: int
    ) -> Any:
        self.chunk_requests.append((statement_id, chunk_index))
        chunk = self._chunks[chunk_index]
        if isinstance(chunk, Exception):
            raise chunk
        return chunk


class _FakeWorkspaceClient:
    def __init__(self, result: Any, chunks: dict[int, Any] | None = None) -> None:
        self.statement_execution = _FakeStatementExecution(result, chunks)


def _make_tool(
    monkeypatch: pytest.MonkeyPatch,
    result: Any,
    chunks: dict[int, Any] | None = None,
) -> DatabricksQueryTool:
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "token")
    tool = DatabricksQueryTool(default_warehouse_id="warehouse-1")
    tool._workspace_client = _FakeWorkspaceClient(result, chunks)  # type: ignore[assignment]
    return tool


def _result_with_rows(rows: list[list[Any]]) -> Any:
    return SimpleNamespace(
        status=SimpleNamespace(state="SUCCEEDED"),
        manifest=SimpleNamespace(
            schema=SimpleNamespace(
                columns=[SimpleNamespace(name=name) for name in SCHEMA_COLUMNS]
            )
        ),
        result=SimpleNamespace(data_array=[rows], data=None),
    )


def _result_with_first_chunk(
    rows: list[list[Any]], next_chunk_index: int | None
) -> Any:
    """Statement response carrying the first chunk, as the real API returns."""
    return SimpleNamespace(
        status=SimpleNamespace(state="SUCCEEDED"),
        manifest=SimpleNamespace(
            schema=SimpleNamespace(
                columns=[SimpleNamespace(name=name) for name in SCHEMA_COLUMNS]
            )
        ),
        result=SimpleNamespace(
            data_array=rows, data=None, next_chunk_index=next_chunk_index
        ),
    )


def _chunk(rows: list[list[Any]], next_chunk_index: int | None = None) -> Any:
    return SimpleNamespace(data_array=rows, next_chunk_index=next_chunk_index)


def _header_columns(output: str) -> list[str]:
    return [part.strip() for part in output.splitlines()[0].split("|")]


def test_result_columns_follow_schema_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Columns must keep the order reported by the result schema."""
    tool = _make_tool(monkeypatch, _result_with_rows([[1, 2, 3, 4, 5]]))

    output = tool._run(query="SELECT * FROM my_table")

    assert _header_columns(output) == SCHEMA_COLUMNS


def test_extra_values_are_appended_after_schema_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Values without a schema column go to the end, not into the middle."""
    tool = _make_tool(monkeypatch, _result_with_rows([[1, 2, 3, 4, 5, 6]]))

    output = tool._run(query="SELECT * FROM my_table")

    assert _header_columns(output) == [*SCHEMA_COLUMNS, "Column_5"]


def test_rows_from_later_chunks_are_included(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows beyond the first result chunk must not be silently dropped."""
    tool = _make_tool(
        monkeypatch,
        _result_with_first_chunk([[11, 12, 13, 14, 15]], next_chunk_index=1),
        chunks={
            1: _chunk([[21, 22, 23, 24, 25]], next_chunk_index=2),
            2: _chunk([[31, 32, 33, 34, 35]]),
        },
    )

    output = tool._run(query="SELECT * FROM my_table")

    assert "(3 rows returned)" in output
    assert output.index("11") < output.index("21") < output.index("31")
    execution = tool._workspace_client.statement_execution  # type: ignore[union-attr]
    assert execution.chunk_requests == [("statement-1", 1), ("statement-1", 2)]


def test_chunk_fetch_failure_is_reported_not_silently_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed chunk fetch surfaces an error instead of a partial result."""
    tool = _make_tool(
        monkeypatch,
        _result_with_first_chunk([[11, 12, 13, 14, 15]], next_chunk_index=1),
        chunks={1: RuntimeError("boom")},
    )

    output = tool._run(query="SELECT * FROM my_table")

    assert "Error fetching result chunk 1: boom" in output
    assert "rows returned" not in output


def test_repeated_chunk_index_does_not_loop_forever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A next_chunk_index that repeats is reported instead of looping."""
    tool = _make_tool(
        monkeypatch,
        _result_with_first_chunk([[11, 12, 13, 14, 15]], next_chunk_index=1),
        chunks={1: _chunk([[21, 22, 23, 24, 25]], next_chunk_index=1)},
    )

    output = tool._run(query="SELECT * FROM my_table")

    assert "chunk index 1 repeated" in output
