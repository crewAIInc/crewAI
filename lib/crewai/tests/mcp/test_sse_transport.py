"""The legacy SSE transport against servers scripted to behave in one way."""

import pytest

from crewai.mcp.client import MCPClient
from crewai.mcp.exceptions import MCPConnectionError
from crewai.mcp.transports.sse import SSETransport
from crewai.mcp.types import JSONRPCMessage
from tests.mcp.servers import Reply, Request, ScriptedServer, event, serve


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])


def naming_endpoint(endpoint: str, stay_open: bool = True) -> ScriptedServer:
    """A server whose event stream names *endpoint* and says nothing else."""

    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(
                events=[event(endpoint, name="endpoint")], stay_open=stay_open
            )
        return Reply(status=202)

    return ScriptedServer(respond)


@pytest.mark.asyncio
async def test_a_server_that_cannot_be_reached_raises_connection_error():
    transport = SSETransport(
        url="http://localhost:9999/sse",
        headers={"Authorization": "Bearer test"},
    )

    with pytest.raises(ConnectionError, match="Failed to connect to SSE MCP server"):
        await transport.connect()

    assert transport.connected is False


@pytest.mark.asyncio
async def test_messages_are_posted_to_the_endpoint_the_server_names():
    server = naming_endpoint("/messages/?session_id=abc")
    with serve(server) as url:
        async with SSETransport(
            url=f"{url}/sse", headers={"authorization": "Bearer t"}
        ) as transport:
            await transport.send(JSONRPCMessage(method="notifications/initialized"))

    opened, posted = server.requests
    assert (opened.method, opened.path) == ("GET", "/sse")
    assert (posted.method, posted.path) == ("POST", "/messages/")
    assert posted.json == {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert {r.headers["authorization"] for r in server.requests} == {"Bearer t"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    ["http://attacker.example.test/messages", "https://127.0.0.1/messages", "//other/x"],
)
async def test_an_endpoint_on_another_origin_is_rejected(endpoint):
    server = naming_endpoint(endpoint)
    with serve(server) as url:
        with pytest.raises(
            ConnectionError,
            match="Failed to connect to SSE MCP server: "
            "Endpoint origin does not match connection origin",
        ):
            await SSETransport(url=f"{url}/sse").connect()

    assert [r.method for r in server.requests] == ["GET"]


@pytest.mark.asyncio
async def test_a_refused_stream_fails_the_connection_with_the_status():
    with serve(ScriptedServer(lambda request: Reply(status=403))) as url:
        transport = SSETransport(url=f"{url}/sse?token=hunter2")
        with pytest.raises(ConnectionError, match="HTTP 403 Forbidden") as raised:
            await transport.connect()

    assert "hunter2" not in str(raised.value)
    assert transport.connected is False


@pytest.mark.asyncio
async def test_a_stream_the_server_closes_fails_the_waiting_request():
    with serve(naming_endpoint("/messages", stay_open=False)) as url:
        client = MCPClient(SSETransport(url=f"{url}/sse"), connect_timeout=5)
        with pytest.raises(
            MCPConnectionError, match="The MCP server closed its event stream"
        ):
            await client.connect()


@pytest.mark.asyncio
async def test_a_refused_message_raises_the_status():
    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(events=[event("/messages", name="endpoint")], stay_open=True)
        return Reply(status=401)

    with serve(ScriptedServer(respond)) as url:
        async with SSETransport(url=f"{url}/sse") as transport:
            with pytest.raises(MCPConnectionError, match="HTTP 401 Unauthorized"):
                await transport.send(JSONRPCMessage(id=0, method="ping"))


@pytest.mark.asyncio
async def test_relative_endpoint_resolves_against_redirected_path():
    def respond(request: Request) -> Reply:
        if request.method == "GET" and request.path == "/sse":
            return Reply(status=307, headers={"location": "/v2/sse"})
        if request.method == "GET" and request.path == "/v2/sse":
            return Reply(
                events=[event("messages?session=1", name="endpoint")], stay_open=True
            )
        return Reply(status=202)

    server = ScriptedServer(respond)
    with serve(server) as url:
        async with SSETransport(url=f"{url}/sse") as transport:
            await transport.send(JSONRPCMessage(method="notifications/initialized"))

    posted = next(r for r in server.requests if r.method == "POST")
    assert posted.path == "/v2/messages"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint_value",
    ["https://mcp.example.test/messages", "/messages"],
)
async def test_endpoint_after_https_upgrade_redirect_is_accepted_and_stays_https(
    endpoint_value: str, monkeypatch: pytest.MonkeyPatch
):
    import asyncio

    import httpx

    seen: list[httpx.Request] = []

    class OpenStream(httpx.AsyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        async def __aiter__(self):
            yield self._payload
            await asyncio.sleep(10)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "GET" and request.url.scheme == "http":
            return httpx.Response(
                307, headers={"location": "https://mcp.example.test/sse"}
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=OpenStream(event(endpoint_value, name="endpoint").encode()),
            )
        return httpx.Response(202)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "crewai.mcp.transports.sse.httpx.AsyncClient",
        lambda **kwargs: real_async_client(
            transport=httpx.MockTransport(handler), **kwargs
        ),
    )

    async with SSETransport(url="http://mcp.example.test/sse") as transport:
        await transport.send(JSONRPCMessage(method="notifications/initialized"))

    posted = next(r for r in seen if r.method == "POST")
    assert str(posted.url) == "https://mcp.example.test/messages"


@pytest.mark.asyncio
async def test_endpoint_with_equivalent_default_port_and_host_case_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
):
    import asyncio

    import httpx

    seen: list[httpx.Request] = []

    class OpenStream(httpx.AsyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        async def __aiter__(self):
            yield self._payload
            await asyncio.sleep(10)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=OpenStream(
                    event("https://mcp.example.test/messages", name="endpoint").encode()
                ),
            )
        return httpx.Response(202)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "crewai.mcp.transports.sse.httpx.AsyncClient",
        lambda **kwargs: real_async_client(
            transport=httpx.MockTransport(handler), **kwargs
        ),
    )

    async with SSETransport(url="https://MCP.Example.Test:443/sse") as transport:
        await transport.send(JSONRPCMessage(method="notifications/initialized"))

    posted = next(r for r in seen if r.method == "POST")
    assert str(posted.url) == "https://mcp.example.test/messages"


@pytest.mark.asyncio
async def test_endpoint_injecting_userinfo_is_rejected():
    def respond(request: Request) -> Reply:
        if request.method == "GET":
            host = request.headers["host"]
            return Reply(
                events=[event(f"http://user:pass@{host}/messages", name="endpoint")],
                stay_open=True,
            )
        return Reply(status=202)

    with serve(ScriptedServer(respond)) as url:
        with pytest.raises(
            ConnectionError,
            match="Endpoint origin does not match connection origin",
        ):
            await SSETransport(url=f"{url}/sse").connect()
