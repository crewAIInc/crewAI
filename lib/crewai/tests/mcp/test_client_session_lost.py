"""MCPClient starts a new session when the server drops the old one (HTTP 404).

Session-lost recovery is only safe for idempotent operations (discovery calls).
For tool calls it cannot be used because the MCP SDK can report session loss
from post-call validation even though the tool already ran.
"""

from typing import Any

from mcp.shared.exceptions import McpError
from mcp.types import ErrorData
import pytest

from crewai.mcp.client import MCPClient
from crewai.mcp.transports.stdio import StdioTransport


def _session_terminated() -> McpError:
    # What the mcp SDK raises when the server answers the session id with 404.
    return McpError(ErrorData(code=32600, message="Session terminated"))


class FakeSession:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls = 0

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls += 1
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _client(first: FakeSession, after_reconnect: list[FakeSession], max_retries: int = 3) -> MCPClient:
    client = MCPClient(StdioTransport(command="unused"), max_retries=max_retries)
    client._session = first
    client._initialized = True
    client.transport._connected = True
    sessions = iter(after_reconnect)

    async def cleanup() -> None:
        client._session = None
        client._initialized = False
        client.transport._connected = False

    async def connect() -> MCPClient:
        client._session = next(sessions)
        client._initialized = True
        client.transport._connected = True
        return client

    client._cleanup_on_error = cleanup  # type: ignore[method-assign]
    client.connect = connect  # type: ignore[method-assign]
    return client


def _call(client: MCPClient):
    return lambda: client.session.call_tool("echo", {"text": "hi"})


# --- Idempotent operations (discovery) ---


@pytest.mark.asyncio
async def test_idempotent_a_dropped_session_is_replaced_and_the_call_succeeds() -> None:
    dead, fresh = FakeSession(_session_terminated()), FakeSession("ok")
    client = _client(dead, [fresh])

    result = await client._retry_operation(_call(client), timeout=5, idempotent=True)
    assert result == "ok"
    assert (dead.calls, fresh.calls) == (1, 1)
    assert client.connected


@pytest.mark.asyncio
async def test_idempotent_the_call_is_sent_once_more_even_with_a_single_attempt() -> None:
    client = _client(FakeSession(_session_terminated()), [FakeSession("ok")], max_retries=1)

    result = await client._retry_operation(_call(client), timeout=5, idempotent=True)
    assert result == "ok"


@pytest.mark.asyncio
async def test_idempotent_a_second_dropped_session_fails_and_leaves_the_client_disconnected() -> None:
    client = _client(FakeSession(_session_terminated()), [FakeSession(_session_terminated())])

    with pytest.raises(ConnectionError, match="lost again after reconnecting"):
        await client._retry_operation(_call(client), timeout=5, idempotent=True)
    assert not client.connected


# --- Non-idempotent operations (tool calls) ---


@pytest.mark.asyncio
async def test_tool_call_session_lost_fails_without_retry() -> None:
    """A tool call cannot be retried because the tool may have run."""
    dead = FakeSession(_session_terminated())
    client = _client(dead, [FakeSession("ok")])

    with pytest.raises(ConnectionError, match="may have run"):
        await client._retry_operation(_call(client), timeout=5, idempotent=False)
    # Only the first call was made, no retry.
    assert dead.calls == 1
    # Client is disconnected after cleanup.
    assert not client.connected


@pytest.mark.asyncio
async def test_tool_call_session_lost_cleans_up_session() -> None:
    """The dead session is cleaned up even without retry."""
    dead = FakeSession(_session_terminated())
    client = _client(dead, [])

    with pytest.raises(ConnectionError):
        await client._retry_operation(_call(client), timeout=5, idempotent=False)
    assert client._session is None
    assert not client._initialized


# --- Other errors (not session-lost) ---


@pytest.mark.asyncio
async def test_a_tool_error_that_mentions_a_session_is_not_retried() -> None:
    """An error from the tool itself is not the SDK's 404 report."""
    tool_error = FakeSession(McpError(ErrorData(code=-32603, message="Browser session not found")))
    client = _client(tool_error, [])

    with pytest.raises(ValueError, match="Resource not found"):
        await client._retry_operation(_call(client), timeout=5)
    assert tool_error.calls == 1
