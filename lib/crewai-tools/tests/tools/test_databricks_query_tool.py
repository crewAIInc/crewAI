"""Tests for the Databricks SQL query tool."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from crewai_tools.tools.databricks_query_tool.databricks_query_tool import (
    DatabricksQueryTool,
    DatabricksQueryToolSchema,
)


SCHEMA_COLUMNS = ["alpha", "beta", "gamma", "delta", "epsilon"]


class _FakeStatementExecution:
    def __init__(self, result: Any) -> None:
        self._result = result

    def execute_statement(self, **kwargs: Any) -> Any:
        return SimpleNamespace(statement_id="statement-1")

    def get_statement(self, statement_id: str) -> Any:
        return self._result


class _FakeWorkspaceClient:
    def __init__(self, result: Any) -> None:
        self.statement_execution = _FakeStatementExecution(result)


def _make_tool(monkeypatch: pytest.MonkeyPatch, result: Any) -> DatabricksQueryTool:
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "token")
    tool = DatabricksQueryTool(default_warehouse_id="warehouse-1")
    tool._workspace_client = _FakeWorkspaceClient(result)  # type: ignore[assignment]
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


def test_negative_row_limit_is_rejected() -> None:
    """A negative row_limit must fail validation, not become LIMIT -5."""
    with pytest.raises(ValidationError):
        DatabricksQueryToolSchema(query="SELECT * FROM my_table", row_limit=-5)


def test_zero_row_limit_appends_limit_zero() -> None:
    """row_limit=0 means no rows, not an unbounded query."""
    schema = DatabricksQueryToolSchema(query="SELECT * FROM my_table", row_limit=0)

    assert schema.query == "SELECT * FROM my_table LIMIT 0;"


def test_none_row_limit_leaves_query_unbounded() -> None:
    """row_limit=None is the explicit opt-out from the limit."""
    schema = DatabricksQueryToolSchema(query="SELECT * FROM my_table", row_limit=None)

    assert schema.query == "SELECT * FROM my_table"


def test_trailing_semicolon_and_space_stays_one_statement() -> None:
    """A query ending in '; ' must not gain a second statement."""
    schema = DatabricksQueryToolSchema(query="SELECT * FROM my_table; ", row_limit=10)

    assert schema.query == "SELECT * FROM my_table LIMIT 10;"
