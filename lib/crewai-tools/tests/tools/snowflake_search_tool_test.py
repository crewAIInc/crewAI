import asyncio
from unittest.mock import MagicMock, patch

from crewai_tools import SnowflakeConfig, SnowflakeSearchTool
import pytest


# Unit Test Fixtures
@pytest.fixture
def mock_snowflake_connection():
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.description = [("col1",), ("col2",)]
    mock_cursor.fetchall.return_value = [(1, "value1"), (2, "value2")]
    mock_cursor.execute.return_value = None
    mock_conn.cursor.return_value = mock_cursor
    return mock_conn


@pytest.fixture
def mock_config():
    return SnowflakeConfig(
        account="test_account",
        user="test_user",
        password="test_password",
        warehouse="test_warehouse",
        database="test_db",
        snowflake_schema="test_schema",
    )


@pytest.fixture
def snowflake_tool(mock_config):
    with patch("snowflake.connector.connect"):
        tool = SnowflakeSearchTool(config=mock_config)
        yield tool


# Unit Tests
@pytest.mark.asyncio
async def test_successful_query_execution(snowflake_tool, mock_snowflake_connection):
    with patch.object(snowflake_tool, "_create_connection") as mock_create_conn:
        mock_create_conn.return_value = mock_snowflake_connection

        results = await snowflake_tool._run(
            query="SELECT * FROM test_table", timeout=300
        )

        assert len(results) == 2
        assert results[0]["col1"] == 1
        assert results[0]["col2"] == "value1"
        mock_snowflake_connection.cursor.assert_called_once()


@pytest.mark.asyncio
async def test_connection_pooling(snowflake_tool, mock_snowflake_connection):
    with patch.object(snowflake_tool, "_create_connection") as mock_create_conn:
        mock_create_conn.return_value = mock_snowflake_connection

        await asyncio.gather(
            snowflake_tool._run("SELECT 1"),
            snowflake_tool._run("SELECT 2"),
            snowflake_tool._run("SELECT 3"),
        )

        # Should reuse connections from pool
        assert mock_create_conn.call_count <= snowflake_tool.pool_size


@pytest.mark.asyncio
async def test_cleanup_on_deletion(snowflake_tool, mock_snowflake_connection):
    with patch.object(snowflake_tool, "_create_connection") as mock_create_conn:
        mock_create_conn.return_value = mock_snowflake_connection

        await snowflake_tool._get_connection()

        async with snowflake_tool._pool_lock:
            snowflake_tool._connection_pool.append(mock_snowflake_connection)

        # Trigger cleanup
        snowflake_tool.__del__()

        mock_snowflake_connection.close.assert_called_once()


def test_config_validation():
    # Test missing required fields
    with pytest.raises(ValueError):
        SnowflakeConfig()

    with pytest.raises(ValueError):
        SnowflakeConfig(
            account="invalid//account", user="test_user", password="test_pass"
        )

    with pytest.raises(ValueError):
        SnowflakeConfig(account="test_account", user="test_user")


def test_missing_connector_installs_the_extra(mock_config):
    # The extra carries the version floors, so a bare package install would
    # skip them.
    module = "crewai_tools.tools.snowflake_search_tool.snowflake_search_tool"
    with (
        patch(f"{module}.SNOWFLAKE_AVAILABLE", False),
        patch("click.confirm", return_value=True),
        patch("subprocess.run") as run,
    ):
        SnowflakeSearchTool(config=mock_config)

    run.assert_called_once_with(["uv", "add", "crewai-tools[snowflake]"], check=True)


class _FakeCursor:
    """Cursor that tracks the session database/schema its connection selected."""

    def __init__(self, conn):
        self.conn = conn
        self.description = [("db",), ("schema",)]

    def execute(self, query, timeout=None):
        self.conn.executed.append(query)
        if query.startswith("USE DATABASE "):
            self.conn.database = query.removeprefix("USE DATABASE ")
        elif query.startswith("USE SCHEMA "):
            self.conn.schema = query.removeprefix("USE SCHEMA ")

    def fetchall(self):
        return [(self.conn.database, self.conn.schema)]

    def close(self):
        pass


class _FakeConnection:
    def __init__(self, database="default_db", schema="default_schema"):
        self.database = database
        self.schema = schema
        self.executed = []
        self.closed = False

    def cursor(self):
        return _FakeCursor(self)

    def close(self):
        self.closed = True


def _tool_with_fake_connections(monkeypatch, **config_kwargs):
    from crewai_tools.tools.snowflake_search_tool import (
        snowflake_search_tool as module,
    )

    monkeypatch.setattr(module, "SNOWFLAKE_AVAILABLE", True)
    module._query_cache.clear()
    config = SnowflakeConfig(
        account="test_account",
        user="test_user",
        password="test_password",  # noqa: S106
        **config_kwargs,
    )
    tool = SnowflakeSearchTool(config=config)
    connections = []

    def create_connection():
        conn = _FakeConnection(
            database=config.database or "default_db",
            schema=config.snowflake_schema or "default_schema",
        )
        connections.append(conn)
        return conn

    tool._create_connection = create_connection
    return tool, connections


@pytest.mark.asyncio
async def test_same_query_against_different_databases_is_not_cached_together(
    monkeypatch,
):
    tool, _ = _tool_with_fake_connections(
        monkeypatch, database="default_db", snowflake_schema="default_schema"
    )
    query = "SELECT current_database() AS db, current_schema() AS schema"

    first = await tool._run(query, database="db_a")
    second = await tool._run(query, database="db_b")
    third = await tool._run(query, snowflake_schema="schema_b")

    assert first == [{"db": "db_a", "schema": "default_schema"}]
    assert second == [{"db": "db_b", "schema": "default_schema"}]
    assert third == [{"db": "default_db", "schema": "schema_b"}]


@pytest.mark.asyncio
async def test_use_statements_execute_on_every_call(monkeypatch):
    tool, connections = _tool_with_fake_connections(
        monkeypatch, database="default_db", snowflake_schema="default_schema"
    )
    query = "SELECT current_database() AS db, current_schema() AS schema"

    await tool._run(query, database="db_a", snowflake_schema="schema_a")
    await tool._run(query, database="db_a", snowflake_schema="schema_a")

    executed = [statement for conn in connections for statement in conn.executed]
    assert executed.count("USE DATABASE db_a") == 2
    assert executed.count("USE SCHEMA schema_a") == 2


@pytest.mark.asyncio
async def test_call_without_override_selects_configured_database(monkeypatch):
    tool, _ = _tool_with_fake_connections(
        monkeypatch, database="default_db", snowflake_schema="default_schema"
    )
    query = "SELECT current_database() AS db, current_schema() AS schema"

    await tool._run(query, database="db_a", snowflake_schema="schema_a")
    result = await tool._run(query)

    assert result == [{"db": "default_db", "schema": "default_schema"}]


@pytest.mark.asyncio
async def test_override_without_configured_default_does_not_leak(monkeypatch):
    # With no configured database there is no USE statement that resets the
    # session, so the pooled connection an override ran on must not be reused
    # for a later call that asked for no override.
    tool, connections = _tool_with_fake_connections(monkeypatch)
    query = "SELECT current_database() AS db, current_schema() AS schema"

    await tool._run(query, database="db_a")
    result = await tool._run(query)

    assert result == [{"db": "default_db", "schema": "default_schema"}]
    assert connections[0].closed
