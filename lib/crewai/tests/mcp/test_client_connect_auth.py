"""How MCPClient.connect() reports a connection that fails, hangs or is cancelled."""

import asyncio
from contextlib import contextmanager
import socket

import pytest

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.mcp_events import MCPConnectionFailedEvent
from crewai.mcp.client import MCPClient
from crewai.mcp.exceptions import (
    MCPAuthenticationError,
    MCPConnectionError,
    MCPHTTPError,
)
from crewai.mcp.transports.base import BaseTransport, TransportType
from crewai.mcp.transports.http import HTTPTransport
from crewai.mcp.transports.sse import SSETransport
from crewai.mcp.types import JSONRPCMessage
from tests.mcp.servers import Reply, Request, ScriptedServer, minimal_mcp, serve


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])


@contextmanager
def connection_failures():
    events: list[MCPConnectionFailedEvent] = []
    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(MCPConnectionFailedEvent)
        def _capture(_: object, event: MCPConnectionFailedEvent) -> None:
            events.append(event)

        yield events
        assert crewai_event_bus.flush(timeout=10)


def never_answers(request: Request) -> Reply:
    return Reply(events=[], stay_open=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transport_class", "path"), [(HTTPTransport, "/mcp"), (SSETransport, "/sse")]
)
async def test_refused_credentials_raise_and_report_authentication(
    transport_class, path
):
    with serve(ScriptedServer(lambda request: Reply(status=401))) as url:
        client = MCPClient(transport_class(url=f"{url}{path}"))
        with connection_failures() as failures:
            with pytest.raises(MCPAuthenticationError, match="401 Unauthorized") as raised:
                await client.connect()

    assert raised.value.status_code == 401
    (failure,) = failures
    assert failure.error_type == "authentication"
    assert failure.status_code == 401
    assert "401 Unauthorized" in failure.error
    assert failure.server_url == f"{url}{path}"
    assert client.connected is False


@pytest.mark.asyncio
async def test_another_refusal_raises_and_reports_the_http_status():
    with serve(ScriptedServer(lambda request: Reply(status=503))) as url:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp"))
        with connection_failures() as failures:
            with pytest.raises(MCPHTTPError, match="503 Service Unavailable"):
                await client.connect()

    (failure,) = failures
    assert (failure.error_type, failure.status_code) == ("http_error", 503)


@pytest.mark.asyncio
async def test_an_unreachable_server_raises_and_reports_a_network_failure():
    with socket.socket() as placeholder:
        placeholder.bind(("127.0.0.1", 0))
        port = placeholder.getsockname()[1]

    client = MCPClient(HTTPTransport(url=f"http://127.0.0.1:{port}/mcp"))
    with connection_failures() as failures:
        with pytest.raises(MCPConnectionError, match="Failed to connect to MCP server"):
            await client.connect()

    (failure,) = failures
    assert (failure.error_type, failure.status_code) == ("network", None)


@pytest.mark.asyncio
async def test_a_server_that_never_answers_times_out():
    with serve(ScriptedServer(never_answers)) as url:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp"), connect_timeout=1)
        with connection_failures() as failures:
            with pytest.raises(
                MCPConnectionError, match="MCP connection timed out after 1 seconds"
            ):
                await client.connect()

    (failure,) = failures
    assert failure.error_type == "timeout"
    assert client.connected is False


@pytest.mark.asyncio
async def test_a_cancelled_connect_stays_cancelled_and_reports_it():
    server = ScriptedServer(never_answers)
    with serve(server) as url:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp"))
        with connection_failures() as failures:
            connecting = asyncio.create_task(client.connect())
            while not server.requests:
                await asyncio.sleep(0.01)
            connecting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await connecting

    (failure,) = failures
    assert (failure.error_type, failure.error) == ("cancelled", "Connection cancelled")
    assert client.connected is False


@pytest.mark.asyncio
async def test_a_client_connects_after_an_earlier_attempt_was_refused():
    refused: list[Request] = []

    def respond(request: Request) -> Reply:
        if not refused:
            refused.append(request)
            return Reply(status=401)
        return minimal_mcp(request)

    with serve(ScriptedServer(respond)) as url:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp"), max_retries=1)
        with pytest.raises(MCPAuthenticationError):
            await client.connect()

        async with client:
            assert await client.call_tool("echo", {"n": 1}) == '{"n": 1}'


@pytest.mark.asyncio
async def test_disconnect_keeps_a_typed_error_a_transport_raises_while_closing():
    refusal = MCPAuthenticationError(401)

    class RefusedOnClose(BaseTransport):
        @property
        def transport_type(self) -> TransportType:
            return TransportType.STREAMABLE_HTTP

        async def connect(self) -> "RefusedOnClose":
            self._open()
            return self

        async def send(self, message: JSONRPCMessage) -> None:
            if message.id is not None:
                self._deliver(
                    JSONRPCMessage(id=message.id, result={"protocolVersion": "2025-06-18"})
                )

        async def disconnect(self) -> None:
            self._close()
            raise refusal

    client = MCPClient(RefusedOnClose())
    await client.connect()

    with pytest.raises(MCPAuthenticationError) as raised:
        await client.disconnect()

    assert raised.value is refusal
    assert client.connected is False
