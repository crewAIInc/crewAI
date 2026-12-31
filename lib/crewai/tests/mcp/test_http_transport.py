"""The streamable HTTP transport against servers scripted to behave in one way."""

import asyncio

import httpx
from pydantic import ValidationError
import pytest

from crewai.mcp.client import MCPClient
from crewai.mcp.exceptions import (
    MCPAuthenticationError,
    MCPConnectionError,
    MCPHTTPError,
)
from crewai.mcp.transports.http import HTTPTransport
from crewai.mcp.types import JSONRPCMessage
from tests.mcp.servers import (
    Reply,
    Request,
    ScriptedServer,
    event,
    json_reply,
    minimal_mcp,
    result,
    serve,
)


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])

ANSWER = {"content": [{"type": "text", "text": "the answer"}]}


def answering_tool_calls_with(respond_to_call):
    """A correct server, except for how it answers ``tools/call``."""

    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/call":
            return respond_to_call(request)
        return minimal_mcp(request)

    return ScriptedServer(respond)


def client_for(url: str, **transport_options) -> MCPClient:
    return MCPClient(
        HTTPTransport(url=f"{url}/mcp", **transport_options),
        execution_timeout=5,
        max_retries=1,
    )


@pytest.mark.asyncio
async def test_session_id_and_protocol_version_ride_on_every_later_request():
    server = ScriptedServer()
    with serve(server) as url:
        async with client_for(url, headers={"x-tenant": "acme"}) as client:
            assert await client.call_tool("echo", {"q": "hi"}) == '{"q": "hi"}'

    first, *later = server.requests
    assert first.json["method"] == "initialize"
    assert first.json["params"]["clientInfo"]["name"] == "crewai"
    assert "mcp-session-id" not in first.headers
    assert [r.headers["mcp-session-id"] for r in later] == ["session-1"] * len(later)
    assert {r.headers["mcp-protocol-version"] for r in later} == {
        first.json["params"]["protocolVersion"]
    }
    assert {r.headers["x-tenant"] for r in server.requests} == {"acme"}
    assert [r.json["method"] for r in later[:-1]] == [
        "notifications/initialized",
        "tools/call",
    ]


@pytest.mark.asyncio
async def test_disconnect_ends_the_session_the_server_opened():
    server = ScriptedServer()
    with serve(server) as url:
        async with client_for(url):
            pass

    assert server.requests[-1].method == "DELETE"
    assert server.requests[-1].headers["mcp-session-id"] == "session-1"


@pytest.mark.asyncio
async def test_disconnect_sends_nothing_when_the_server_keeps_no_session():
    def respond(request: Request) -> Reply:
        reply = minimal_mcp(request)
        reply.headers.pop("mcp-session-id", None)
        return reply

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url):
            pass

    assert {r.method for r in server.requests} == {"POST"}


@pytest.mark.asyncio
async def test_disconnect_succeeds_when_the_server_refuses_to_end_sessions():
    def respond(request: Request) -> Reply:
        return Reply(status=405) if request.method == "DELETE" else minimal_mcp(request)

    with serve(ScriptedServer(respond)) as url:
        client = client_for(url)
        await client.connect()
        await client.disconnect()

    assert client.connected is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error_class", "phrase"),
    [
        (401, MCPAuthenticationError, "HTTP 401 Unauthorized"),
        (403, MCPAuthenticationError, "HTTP 403 Forbidden"),
        (500, MCPHTTPError, "HTTP 500 Internal Server Error"),
    ],
)
async def test_a_refused_handshake_raises_the_typed_error(status, error_class, phrase):
    server = ScriptedServer(lambda request: Reply(status=status))
    with serve(server) as url:
        client = MCPClient(HTTPTransport(url=f"{url}/mcp?api_key=hunter2"))
        with pytest.raises(error_class, match=phrase) as raised:
            await client.connect()

    assert raised.value.status_code == status
    assert "hunter2" not in str(raised.value)
    assert client.connected is False


def expiring_sessions(expired: set[str]) -> ScriptedServer:
    """A correct server that numbers its sessions and refuses tool calls in *expired* ones."""
    opened: list[str] = []

    def respond(request: Request) -> Reply:
        call = request.json or {}
        if call.get("method") == "initialize":
            opened.append(f"session-{len(opened) + 1}")
            reply = minimal_mcp(request)
            reply.headers["mcp-session-id"] = opened[-1]
            return reply
        if call.get("method") == "tools/call" and request.headers.get("mcp-session-id") in expired:
            return Reply(status=404)
        return minimal_mcp(request)

    return ScriptedServer(respond)


@pytest.mark.asyncio
async def test_a_session_the_server_ended_is_started_again_and_the_call_retried():
    server = expiring_sessions({"session-1"})
    with serve(server) as url:
        async with client_for(url) as client:
            assert await client.call_tool("echo", {"n": 1}) == '{"n": 1}'

    restart = server.requests[server.requests.index(server.calls("initialize")[1]) :]
    assert "mcp-session-id" not in restart[0].headers
    assert [(r.json["method"], r.headers["mcp-session-id"]) for r in restart[1:3]] == [
        ("notifications/initialized", "session-2"),
        ("tools/call", "session-2"),
    ]
    assert [r.headers["mcp-session-id"] for r in server.calls("tools/call")] == [
        "session-1",
        "session-2",
    ]


@pytest.mark.asyncio
async def test_calls_that_meet_the_same_ended_session_share_one_new_session():
    server = expiring_sessions({"session-1"})
    with serve(server) as url:
        async with client_for(url) as client:
            answers = await asyncio.gather(
                *(client.call_tool("echo", {"n": n}) for n in range(3))
            )

    assert answers == [f'{{"n": {n}}}' for n in range(3)]
    assert len(server.calls("initialize")) == 2


@pytest.mark.asyncio
async def test_a_call_refused_again_by_the_new_session_fails_with_the_status():
    server = expiring_sessions({"session-1", "session-2"})
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(MCPHTTPError, match="HTTP 404 Not Found") as raised:
                await client.call_tool("echo")

    assert raised.value.status_code == 404
    assert len(server.calls("initialize")) == 2
    assert len(server.calls("tools/call")) == 2


@pytest.mark.asyncio
async def test_a_404_without_a_session_fails_once_with_the_status():
    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/call":
            return Reply(status=404)
        reply = minimal_mcp(request)
        reply.headers.pop("mcp-session-id", None)
        return reply

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with MCPClient(HTTPTransport(url=f"{url}/mcp")) as client:
            with pytest.raises(MCPHTTPError, match="HTTP 404 Not Found") as raised:
                await client.call_tool("echo")

    assert raised.value.status_code == 404
    assert len(server.calls("initialize")) == 1
    assert len(server.calls("tools/call")) == 1


@pytest.mark.asyncio
async def test_an_answer_that_is_not_json_or_events_fails_instead_of_hanging():
    server = answering_tool_calls_with(
        lambda request: Reply(headers={"content-type": "text/html"}, body=b"<html>")
    )
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(ConnectionError, match="neither JSON nor an event stream"):
                await client.call_tool("echo")


@pytest.mark.asyncio
async def test_json_that_is_not_json_rpc_fails_instead_of_hanging():
    server = answering_tool_calls_with(lambda request: json_reply(["not", "json-rpc"]))
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(ConnectionError, match="not a JSON-RPC message"):
                await client.call_tool("echo")


@pytest.mark.asyncio
async def test_an_event_stream_answer_is_read_past_what_comes_before_it():
    progress = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}
    server = answering_tool_calls_with(
        lambda request: Reply(
            events=[
                event(id="prime-1"),
                ": a comment line\n\n",
                event(progress),
                event("{ this is not json"),
                event({"jsonrpc": "2.0", "id": "someone-else", "result": {}}),
                event(result(request, ANSWER), id="2"),
            ],
            stay_open=True,
        )
    )
    with serve(server) as url:
        async with client_for(url) as client:
            assert await client.call_tool("echo") == "the answer"


@pytest.mark.asyncio
async def test_a_stream_closed_without_an_answer_fails_instead_of_hanging():
    server = answering_tool_calls_with(lambda request: Reply(events=[": bye\n\n"]))
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(
                MCPConnectionError,
                match="closed the response stream before answering",
            ):
                await client.call_tool("echo")

    assert {r.method for r in server.requests} <= {"POST", "DELETE"}


@pytest.mark.asyncio
async def test_an_answer_that_is_not_json_rpc_is_named_when_the_stream_closes():
    server = answering_tool_calls_with(
        lambda request: Reply(events=[event('{"jsonrpc": "2.0", "id": {}}')])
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


@pytest.mark.asyncio
async def test_a_closed_stream_is_resumed_from_the_last_event_seen():
    asked: list[Request] = []

    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(events=[event(result(asked[0], ANSWER), id="e2")])
        if request.json.get("method") == "tools/call":
            asked.append(request)
            return Reply(events=[event(id="e1", retry=10)])
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            assert await client.call_tool("echo") == "the answer"

    (resumed,) = [r for r in server.requests if r.method == "GET"]
    assert resumed.headers["last-event-id"] == "e1"
    assert resumed.headers["mcp-session-id"] == "session-1"
    assert len(server.calls("tools/call")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error", "message"),
    [
        (503, MCPHTTPError, "HTTP 503 Service Unavailable"),
        (401, MCPAuthenticationError, "HTTP 401 Unauthorized"),
        (404, MCPHTTPError, "HTTP 404 Not Found"),
    ],
)
async def test_resuming_gives_up_after_two_refusals_with_the_status(
    status, error, message
):
    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(status=status)
        if request.json.get("method") == "tools/call":
            return Reply(events=[event(id="e1", retry=10)])
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(error, match=message) as raised:
                await client.call_tool("echo")

    assert raised.value.status_code == status
    assert len([r for r in server.requests if r.method == "GET"]) == 2
    # The server already had the call, so even a 404 must not send it again.
    assert len(server.calls("tools/call")) == 1


@pytest.mark.asyncio
async def test_a_redirect_on_the_same_server_is_followed_with_the_request_intact():
    def respond(request: Request) -> Reply:
        if request.path == "/mcp":
            return Reply(status=307, headers={"location": "/mcp/"})
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url, headers={"authorization": "Bearer t"}) as client:
            assert await client.call_tool("echo", {"q": 1}) == '{"q": 1}'

    (served,) = [r for r in server.calls("tools/call") if r.path == "/mcp/"]
    assert served.method == "POST"
    assert served.headers["authorization"] == "Bearer t"
    assert served.json["params"]["arguments"] == {"q": 1}


@pytest.mark.asyncio
async def test_a_redirect_to_another_server_is_refused_and_sees_no_request():
    elsewhere = ScriptedServer()
    with serve(elsewhere) as elsewhere_url:
        redirecting = ScriptedServer(
            lambda request: Reply(
                status=307, headers={"location": f"{elsewhere_url}/mcp"}
            )
        )
        with serve(redirecting) as url:
            client = client_for(url, headers={"authorization": "Bearer secret"})
            with pytest.raises(MCPHTTPError, match="HTTP 307") as raised:
                await client.connect()

    assert raised.value.status_code == 307
    assert elsewhere.requests == []


@pytest.mark.asyncio
async def test_every_page_of_tools_is_listed():
    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/list":
            cursor = (request.json.get("params") or {}).get("cursor")
            page = {"first": None, "second": "page-2"}
            name = next(n for n, c in page.items() if c == cursor)
            tools = [{"name": name, "inputSchema": {"type": "object"}}]
            more = {"nextCursor": "page-2"} if cursor is None else {}
            return json_reply(result(request, {"tools": tools, **more}))
        return minimal_mcp(request)

    with serve(ScriptedServer(respond)) as url:
        async with client_for(url) as client:
            tools = await client.list_tools()

    assert [tool["name"] for tool in tools] == ["first", "second"]
    assert tools[0]["description"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("asked", "expected"),
    [
        ("ping", {"result": {}}),
        (
            "sampling/createMessage",
            {"error": {"code": -32601, "message": "Method not found: sampling/createMessage"}},
        ),
    ],
)
async def test_a_request_from_the_server_gets_an_answer(asked, expected):
    server = answering_tool_calls_with(
        lambda request: Reply(
            events=[
                event({"jsonrpc": "2.0", "id": "srv-1", "method": asked}),
                event(result(request, ANSWER)),
            ]
        )
    )
    with serve(server) as url:
        async with client_for(url) as client:
            assert await client.call_tool("echo") == "the answer"

    (reply,) = [r for r in server.requests if r.json and r.json.get("id") == "srv-1"]
    assert reply.json == {"jsonrpc": "2.0", "id": "srv-1", **expected}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "error_class", "reported"),
    [
        ("Unauthorized: token expired", ConnectionError, "Authentication failed: Unauthorized: token expired"),
        ("Tool not found: echo", ValueError, "Resource not found: Tool not found: echo"),
        ("backend exploded", ConnectionError, "Operation failed after 1 attempts: backend exploded"),
    ],
)
async def test_a_json_rpc_error_is_reported_with_the_servers_message(
    message, error_class, reported
):
    server = answering_tool_calls_with(
        lambda request: json_reply(
            {
                "jsonrpc": "2.0",
                "id": request.json["id"],
                "error": {"code": -32000, "message": message},
            }
        )
    )
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(error_class) as raised:
                await client.call_tool("echo")

    assert str(raised.value) == reported


@pytest.mark.asyncio
async def test_a_protocol_version_crewai_does_not_speak_fails_the_connection():
    def respond(request: Request) -> Reply:
        if request.json.get("method") == "initialize":
            return json_reply(result(request, {"protocolVersion": "1999-01-01"}))
        return minimal_mcp(request)

    with serve(ScriptedServer(respond)) as url:
        with pytest.raises(
            MCPConnectionError,
            match="Unsupported protocol version from the server: 1999-01-01",
        ):
            await client_for(url).connect()


@pytest.mark.asyncio
async def test_auth_signs_every_request_including_the_one_ending_the_session():
    class Signer(httpx.Auth):
        def auth_flow(self, request):
            request.headers["authorization"] = "Bearer signed"
            yield request

    server = ScriptedServer()
    with serve(server) as url:
        async with client_for(url, auth=Signer()) as client:
            await client.call_tool("echo")

    assert server.requests[-1].method == "DELETE"
    assert {r.headers["authorization"] for r in server.requests} == {"Bearer signed"}


@pytest.mark.asyncio
async def test_sending_before_connecting_is_an_error():
    with pytest.raises(RuntimeError, match="Transport not connected"):
        await HTTPTransport(url="http://127.0.0.1:9/mcp").send(
            JSONRPCMessage(id=0, method="ping")
        )


@pytest.mark.asyncio
async def test_resuming_gives_up_when_server_closes_without_progress():
    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(events=[": keep-alive\n\n"])
        if request.json and request.json.get("method") == "tools/call":
            return Reply(events=[event(id="e1", retry=10)])
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(
                MCPConnectionError,
                match="closed the response stream before answering",
            ):
                await asyncio.wait_for(client.call_tool("echo"), timeout=2)

    assert len([r for r in server.requests if r.method == "GET"]) == 2
    assert len(server.calls("tools/call")) == 1


@pytest.mark.asyncio
async def test_resuming_gives_up_when_resume_stream_drops_with_transport_error():
    get_attempts = 0
    post_calls = 0

    class FailingEventStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            raise httpx.ReadError("connection reset mid-stream")
            yield b""  # pragma: no cover

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal get_attempts, post_calls
        if request.method == "GET":
            get_attempts += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=FailingEventStream(),
            )
        if request.method == "DELETE":
            return httpx.Response(200)
        import json

        body = json.loads(request.content)
        method = body.get("method")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={
                    "content-type": "application/json",
                    "mcp-session-id": "session-1",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "serverInfo": {"name": "mock", "version": "1"},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        post_calls += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=event(id="e1", retry=10).encode(),
        )

    transport = HTTPTransport(url="http://mcp.example.test/mcp")
    original_connect = transport.connect

    async def mock_connect():
        await original_connect()
        transport._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return transport

    transport.connect = mock_connect  # type: ignore[method-assign]
    async with MCPClient(transport, execution_timeout=5, max_retries=1) as client:
        with pytest.raises(
            MCPConnectionError,
            match="closed the response stream before answering",
        ):
            await asyncio.wait_for(client.call_tool("echo"), timeout=2)

    assert get_attempts == 2
    assert post_calls == 1


@pytest.mark.asyncio
async def test_resuming_continues_when_each_stream_advances_last_event_id():
    asked: list[Request] = []
    resume_count = 0

    def respond(request: Request) -> Reply:
        nonlocal resume_count
        if request.method == "GET":
            resume_count += 1
            if resume_count == 1:
                assert request.headers["last-event-id"] == "e1"
                return Reply(events=[event(id="e2", retry=10)])
            if resume_count == 2:
                assert request.headers["last-event-id"] == "e2"
                return Reply(events=[event(id="e3", retry=10)])
            assert request.headers["last-event-id"] == "e3"
            return Reply(events=[event(result(asked[0], ANSWER), id="e4")])
        if request.json and request.json.get("method") == "tools/call":
            asked.append(request)
            return Reply(events=[event(id="e1", retry=10)])
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            assert await asyncio.wait_for(client.call_tool("echo"), timeout=2) == (
                "the answer"
            )

    assert resume_count == 3
    assert len(server.calls("tools/call")) == 1


@pytest.mark.asyncio
async def test_resuming_rejects_non_event_stream_content_type():
    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(headers={"content-type": "text/html"}, body=b"<html></html>")
        if request.json and request.json.get("method") == "tools/call":
            return Reply(events=[event(id="e1", retry=10)])
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(MCPConnectionError, match="not an event stream"):
                await asyncio.wait_for(client.call_tool("echo"), timeout=2)

    assert len([r for r in server.requests if r.method == "GET"]) == 1
    assert len(server.calls("tools/call")) == 1
