"""The streamable HTTP transport stops resuming streams that make no progress."""

import asyncio

import httpx
from pydantic import ValidationError
import pytest

from crewai.mcp.client import MCPClient
from crewai.mcp.exceptions import MCPConnectionError
from crewai.mcp.transports.http import HTTPTransport
from crewai.mcp.types import JSONRPCMessage
from tests.mcp.servers import (
    Reply,
    Request,
    ScriptedServer,
    event,
    minimal_mcp,
    serve,
)


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])

PROGRESS = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}
STREAM_HEADERS = {"content-type": "text/event-stream"}


def client_for(url: str) -> MCPClient:
    return MCPClient(
        HTTPTransport(url=f"{url}/mcp"),
        execution_timeout=5,
        max_retries=1,
    )


def server_resuming_with(respond_to_get):
    """A correct server whose GET resumes answer with ``respond_to_get``."""

    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return respond_to_get(request)
        if request.json and request.json.get("method") == "tools/call":
            return Reply(events=[event(id="e1", retry=1)])
        return minimal_mcp(request)

    return ScriptedServer(respond)


def get_count(server: ScriptedServer) -> int:
    return len([r for r in server.requests if r.method == "GET"])


@pytest.mark.asyncio
async def test_resume_loop_stops_after_two_streams_without_progress():
    server = server_resuming_with(lambda request: Reply(events=[": keepalive\n\n"]))
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(
                MCPConnectionError,
                match="closed the response stream before answering",
            ):
                await client.call_tool("echo")

    assert get_count(server) == 2
    assert len(server.calls("tools/call")) == 1


@pytest.mark.asyncio
async def test_resume_loop_stops_after_two_streams_with_only_malformed_messages():
    server = server_resuming_with(
        lambda request: Reply(
            events=[event('{"jsonrpc": "2.0", "id": {}}', id="e2")]
        )
    )
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(
                MCPConnectionError,
                match="closed the response stream before answering. "
                "A message on it was not valid JSON-RPC",
            ) as raised:
                await client.call_tool("echo")

    assert isinstance(raised.value.__cause__, ValidationError)
    assert get_count(server) == 2


@pytest.mark.asyncio
async def test_resume_loop_stops_after_two_non_event_stream_replies():
    server = server_resuming_with(
        lambda request: Reply(
            headers={"content-type": "application/json"}, body=b'{"answer": 1}'
        )
    )
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(
                MCPConnectionError,
                match="closed the response stream before answering",
            ):
                await client.call_tool("echo")

    assert get_count(server) == 2


@pytest.mark.asyncio
async def test_resume_loop_stops_when_the_server_replays_seen_event_ids():
    server = server_resuming_with(
        lambda request: Reply(
            events=[
                event(PROGRESS, id="e2"),
                event(PROGRESS, id="e1"),
            ]
        )
    )
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(
                MCPConnectionError,
                match="closed the response stream before answering",
            ):
                await client.call_tool("echo")

    # The first resume delivers e2 (new), the next two replay only seen ids.
    assert get_count(server) == 3


@pytest.mark.asyncio
async def test_an_empty_event_id_clears_the_resume_marker():
    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(events=[event(id="")])
        if request.json and request.json.get("method") == "tools/call":
            return Reply(events=[event(id="e1", retry=1)])
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(
                MCPConnectionError,
                match="closed the response stream before answering",
            ):
                await client.call_tool("echo")

    assert get_count(server) == 1


class _BrokenEventStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"id: e2\n\n"
        raise httpx.ReadError("connection reset")


@pytest.mark.asyncio
async def test_a_resume_stream_that_breaks_mid_read_counts_as_a_failed_resume():
    gets = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal gets
        if request.method == "POST":
            return httpx.Response(
                200, headers=STREAM_HEADERS, content=b"id: e1\nretry: 1\n\n"
            )
        gets += 1
        return httpx.Response(200, headers=STREAM_HEADERS, stream=_BrokenEventStream())

    transport = HTTPTransport(url="https://example.test/mcp")
    transport._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport._connected = True
    transport._restarting = asyncio.Lock()
    try:
        with pytest.raises(
            MCPConnectionError,
            match="closed the response stream before answering",
        ):
            await asyncio.wait_for(
                transport.send(
                    JSONRPCMessage(
                        id=1, method="tools/call", params={"name": "echo"}
                    )
                ),
                timeout=5,
            )
    finally:
        await transport._client.aclose()

    assert gets == 2
