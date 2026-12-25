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
async def test_a_failed_session_restart_still_allows_a_later_call_to_recover():
    init_count = 0

    def respond(request: Request) -> Reply:
        nonlocal init_count
        call = request.json or {}
        method = call.get("method")
        if method == "initialize":
            init_count += 1
            if init_count == 2:
                return Reply(status=503)
            reply = minimal_mcp(request)
            reply.headers["mcp-session-id"] = (
                "session-1" if init_count == 1 else "session-2"
            )
            return reply
        if (
            method == "tools/call"
            and request.headers.get("mcp-session-id") == "session-1"
        ):
            return Reply(status=404)
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(MCPHTTPError, match="HTTP 503 Service Unavailable"):
                await client.call_tool("echo", {"n": 1})
            assert await client.call_tool("echo", {"n": 2}) == '{"n": 2}'

    assert all("mcp-session-id" in r.headers for r in server.calls("tools/call"))
    assert init_count == 3


@pytest.mark.asyncio
async def test_concurrent_calls_do_not_bypass_restart_after_a_failed_initialize():
    init_count = 0
    saw_404 = 0
    both_saw_404 = asyncio.Event()

    def respond(request: Request) -> Reply:
        nonlocal init_count, saw_404
        call = request.json or {}
        method = call.get("method")
        if method == "initialize":
            init_count += 1
            if init_count == 2:
                return Reply(status=503)
            reply = minimal_mcp(request)
            reply.headers["mcp-session-id"] = (
                "session-1" if init_count == 1 else "session-2"
            )
            return reply
        if (
            method == "tools/call"
            and request.headers.get("mcp-session-id") == "session-1"
        ):
            saw_404 += 1
            return Reply(status=404)
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            transport = client.transport
            assert isinstance(transport, HTTPTransport)
            real_post = transport._post
            post_404_count = 0

            async def barrier_post(message: JSONRPCMessage) -> bool:
                nonlocal post_404_count
                ok = await real_post(message)
                if not ok and message.method == "tools/call":
                    post_404_count += 1
                    if post_404_count == 2:
                        both_saw_404.set()
                    await asyncio.wait_for(both_saw_404.wait(), timeout=2)
                return ok

            transport._post = barrier_post  # type: ignore[method-assign]
            results = await asyncio.gather(
                client.call_tool("echo", {"n": 1}),
                client.call_tool("echo", {"n": 2}),
                return_exceptions=True,
            )

    errors = [r for r in results if isinstance(r, BaseException)]
    successes = [r for r in results if not isinstance(r, BaseException)]
    assert len(errors) == 1
    assert isinstance(errors[0], MCPHTTPError)
    assert errors[0].status_code == 503
    assert len(successes) == 1
    assert all("mcp-session-id" in r.headers for r in server.calls("tools/call"))
    assert init_count == 3
    assert saw_404 == 2


@pytest.mark.asyncio
async def test_a_failed_initialized_notification_restores_recovery_state():
    init_count = 0
    notif_count = 0

    def respond(request: Request) -> Reply:
        nonlocal init_count, notif_count
        call = request.json or {}
        method = call.get("method")
        if method == "initialize":
            init_count += 1
            reply = minimal_mcp(request)
            reply.headers["mcp-session-id"] = f"session-{init_count}"
            return reply
        if method == "notifications/initialized":
            notif_count += 1
            if notif_count == 2:
                return Reply(status=503)
            return minimal_mcp(request)
        if (
            method == "tools/call"
            and request.headers.get("mcp-session-id") == "session-1"
        ):
            return Reply(status=404)
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            with pytest.raises(MCPHTTPError, match="HTTP 503 Service Unavailable"):
                await client.call_tool("echo", {"n": 1})
            assert await client.call_tool("echo", {"n": 2}) == '{"n": 2}'

    assert init_count == 3
    last_call = server.calls("tools/call")[-1]
    assert last_call.headers["mcp-session-id"] == "session-3"


@pytest.mark.asyncio
async def test_concurrent_calls_share_a_restarted_session_when_server_reuses_session_id():
    init_count = 0
    expired_calls = 0
    all_saw_404 = asyncio.Event()

    def respond(request: Request) -> Reply:
        nonlocal init_count, expired_calls
        call = request.json or {}
        method = call.get("method")
        if method == "initialize":
            init_count += 1
            reply = minimal_mcp(request)
            reply.headers["mcp-session-id"] = "session-1"
            return reply
        if method == "tools/call" and init_count == 1:
            expired_calls += 1
            return Reply(status=404)
        return minimal_mcp(request)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with client_for(url) as client:
            transport = client.transport
            assert isinstance(transport, HTTPTransport)
            real_post = transport._post
            post_404_count = 0

            async def barrier_post(message: JSONRPCMessage) -> bool:
                nonlocal post_404_count
                ok = await real_post(message)
                if not ok and message.method == "tools/call":
                    post_404_count += 1
                    if post_404_count == 3:
                        all_saw_404.set()
                    await asyncio.wait_for(all_saw_404.wait(), timeout=2)
                return ok

            transport._post = barrier_post  # type: ignore[method-assign]
            answers = await asyncio.gather(
                *(client.call_tool("echo", {"n": n}) for n in range(3))
            )

    assert answers == [f'{{"n": {n}}}' for n in range(3)]
    assert init_count == 2
    assert expired_calls == 3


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
