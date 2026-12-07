"""MCPClient starts a new session when the server drops the old one (HTTP 404).

The mcp SDK raises the 404 as McpError("Session terminated"). The rejected
request never ran, so the client reconnects and sends it once more. For tool
calls this holds only if tools/call is the last request in the call, so the
client fetches the tool's output schema before the call instead of letting the
SDK list tools after it.
"""

import asyncio
from typing import Any

from mcp.shared.exceptions import McpError
from mcp.types import ErrorData
import pytest

from crewai.mcp.client import MCPClient
from crewai.mcp.transports.stdio import StdioTransport


def _session_terminated() -> McpError:
    # What the mcp SDK raises when the server answers the session id with 404.
    return McpError(ErrorData(code=32600, message="Session terminated"))


class FakeResult:
    def __init__(self, text: str) -> None:
        self.content = text
        self.isError = False


class FakeSession:
    """Mimics mcp.ClientSession: call_tool lists tools afterwards for unknown tools."""

    def __init__(
        self,
        call_result: Any = "ok",
        listed: tuple[str, ...] = ("echo",),
        list_result: BaseException | None = None,
    ) -> None:
        self.call_result = call_result
        self.listed = listed
        self.list_result = list_result
        self.requests: list[str] = []
        self._tool_output_schemas: dict[str, Any] = {}

    async def list_tools(self) -> None:
        self.requests.append("tools/list")
        if self.list_result is not None:
            raise self.list_result
        for name in self.listed:
            self._tool_output_schemas[name] = None

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.requests.append("tools/call")
        if isinstance(self.call_result, BaseException):
            raise self.call_result
        if name not in self._tool_output_schemas:
            await self.list_tools()
        return FakeResult(self.call_result)


def _client(
    first: FakeSession, after_reconnect: list[FakeSession], max_retries: int = 3
) -> MCPClient:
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


async def _call(client: MCPClient) -> Any:
    return await client.call_tool_result("echo", {"text": "hi"})


@pytest.mark.asyncio
async def test_the_output_schema_is_fetched_before_the_tool_call() -> None:
    session = FakeSession()
    client = _client(session, [])

    assert (await _call(client)).content == "ok"
    assert session.requests == ["tools/list", "tools/call"]

    await _call(client)
    assert session.requests == ["tools/list", "tools/call", "tools/call"]


@pytest.mark.asyncio
async def test_a_tool_the_server_does_not_list_is_not_listed_again_after_the_call() -> None:
    session = FakeSession(listed=())
    client = _client(session, [])

    await _call(client)
    assert session.requests == ["tools/list", "tools/call"]


@pytest.mark.asyncio
async def test_a_tool_call_rejected_by_a_dropped_session_is_sent_on_a_new_one() -> None:
    dead, fresh = FakeSession(_session_terminated()), FakeSession()
    client = _client(dead, [fresh])

    assert (await _call(client)).content == "ok"
    assert dead.requests == ["tools/list", "tools/call"]
    assert fresh.requests == ["tools/list", "tools/call"]
    assert client.connected


@pytest.mark.asyncio
async def test_a_dropped_session_during_the_schema_fetch_is_replaced() -> None:
    dead, fresh = FakeSession(list_result=_session_terminated()), FakeSession()
    client = _client(dead, [fresh])

    assert (await _call(client)).content == "ok"
    assert dead.requests == ["tools/list"]
    assert fresh.requests == ["tools/list", "tools/call"]


@pytest.mark.asyncio
async def test_the_call_is_sent_once_more_even_with_a_single_attempt() -> None:
    client = _client(FakeSession(_session_terminated()), [FakeSession()], max_retries=1)

    assert (await _call(client)).content == "ok"


@pytest.mark.asyncio
async def test_a_second_dropped_session_fails_and_leaves_the_client_disconnected() -> None:
    fresh = FakeSession(_session_terminated())
    client = _client(FakeSession(_session_terminated()), [fresh])

    with pytest.raises(ConnectionError, match="lost again after reconnecting"):
        await _call(client)
    assert fresh.requests == ["tools/list", "tools/call"]
    assert not client.connected


class HangingSession(FakeSession):
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.requests.append("tools/call")
        await asyncio.sleep(10)


@pytest.mark.asyncio
async def test_a_retry_that_times_out_raises_connection_error() -> None:
    client = _client(FakeSession(_session_terminated()), [HangingSession()])
    client.execution_timeout = 0.05

    with pytest.raises(ConnectionError, match="timed out"):
        await _call(client)


@pytest.mark.asyncio
async def test_a_tool_error_that_mentions_a_session_is_not_retried() -> None:
    """An error from the tool itself is not the SDK's 404 report."""
    tool_error = FakeSession(
        McpError(ErrorData(code=-32603, message="Browser session not found"))
    )
    client = _client(tool_error, [])

    with pytest.raises(ValueError, match="Resource not found"):
        await _call(client)
    assert tool_error.requests == ["tools/list", "tools/call"]


@pytest.mark.asyncio
async def test_real_client_session_sends_no_tools_list_after_the_call() -> None:
    # Guards the private mcp<2 attribute and the SDK's list-after-call behaviour.
    from mcp import types
    from mcp.server.fastmcp import FastMCP
    from mcp.shared.memory import create_connected_server_and_client_session
    from pydantic import BaseModel

    class Out(BaseModel):
        v: int

    server = FastMCP("lab")
    requests: list[str] = []

    @server.tool()
    def echo(text: str) -> Out:
        requests.append("tools/call")
        return Out(v=1)

    handlers = server._mcp_server.request_handlers
    list_tools = handlers[types.ListToolsRequest]

    async def logged_list_tools(req: Any) -> Any:
        requests.append("tools/list")
        return await list_tools(req)

    handlers[types.ListToolsRequest] = logged_list_tools

    async with create_connected_server_and_client_session(
        server._mcp_server
    ) as session:
        client = MCPClient(StdioTransport(command="unused"))
        client._session = session
        client._initialized = True
        await client._call_tool_impl("echo", {"text": "hi"})

    assert requests == ["tools/list", "tools/call"]
