"""The streamable HTTP transport stops resuming streams that make no progress."""

import asyncio

from crewai.mcp.client import MCPClient
from crewai.mcp.exceptions import MCPConnectionError
from crewai.mcp.transports.http import HTTPTransport
from crewai.mcp.types import JSONRPCMessage
import httpx
from pydantic import ValidationError
import pytest

from tests.mcp.servers import (
    Reply,
    Request,
    ScriptedServer,
    event,
    minimal_mcp,
    result,
    serve,
)


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])

PROGRESS = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}
STREAM_HEADERS = {"content-type": "text/event-stream"}
STOPPED = "closed the response stream before answering"


def server_resuming_with(respond_to_get):
    """A correct server whose GET resumes answer with respond_to_get."""

    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return respond_to_get(request)
        if request.json and request.json.get("method") == "tools/call":
            return Reply(events=[event(id="e1", retry=1)])
        return minimal_mcp(request)

    return ScriptedServer(respond)


def get_count(server: ScriptedServer) -> int:
    return len([r for r in server.requests if r.method == "GET"])


async def failing_call(respond_to_get):
    server = server_resuming_with(respond_to_get)
    with serve(server) as url:
        client = MCPClient(
            HTTPTransport(url=f"{url}/mcp"), execution_timeout=5, max_retries=1
        )
        async with client:
            with pytest.raises(MCPConnectionError, match=STOPPED) as raised:
                await client.call_tool("echo")
    return server, raised.value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "gets", "caused"),
    [
        (Reply(events=[": keepalive\n\n"]), 2, False),
        (Reply(events=[event(PROGRESS)]), 2, False),
        (Reply(events=[event(PROGRESS, id="e2"), event(PROGRESS, id="e1")]), 3, False),
        (
            Reply(headers={"content-type": "application/json"}, body=b'{"answer": 1}'),
            2,
            False,
        ),
        (Reply(events=[event(id="")]), 1, False),
        (Reply(events=[event('{"jsonrpc": "2.0", "id": {}}', id="e2")]), 2, True),
    ],
)
async def test_resume_stops_without_progress(reply, gets, caused):
    server, error = await failing_call(lambda request: reply)

    assert get_count(server) == gets
    assert len(server.calls("tools/call")) == 1
    assert isinstance(error.__cause__, ValidationError) is caused
    if caused:
        assert "not valid JSON-RPC" in str(error)


@pytest.mark.asyncio
async def test_a_repeated_event_id_does_not_drop_a_later_message():
    answer = {"content": [{"type": "text", "text": "the answer"}]}

    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/call":
            return Reply(
                events=[
                    event(PROGRESS, id="e1"),
                    event(result(request, answer), id="e1"),
                ]
            )
        return minimal_mcp(request)

    with serve(ScriptedServer(respond)) as url:
        async with MCPClient(HTTPTransport(url=f"{url}/mcp")) as client:
            assert await client.call_tool("echo") == "the answer"


class _BrokenStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"id: e2\n\n"
        raise httpx.ReadError("connection reset")


@pytest.mark.asyncio
async def test_a_resume_stream_that_breaks_mid_read_is_a_failed_resume():
    gets = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal gets
        if request.method == "POST":
            return httpx.Response(
                200, headers=STREAM_HEADERS, content=b"id: e1\nretry: 1\n\n"
            )
        gets += 1
        return httpx.Response(200, headers=STREAM_HEADERS, stream=_BrokenStream())

    transport = HTTPTransport(url="https://example.test/mcp")
    transport._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport._connected = True
    transport._restarting = asyncio.Lock()
    try:
        with pytest.raises(MCPConnectionError, match=STOPPED):
            await asyncio.wait_for(
                transport.send(JSONRPCMessage(id=1, method="tools/call")), timeout=5
            )
    finally:
        await transport._client.aclose()

    assert gets == 2
