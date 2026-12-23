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
