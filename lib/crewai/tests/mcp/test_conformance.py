"""CrewAI's MCP client against the MCP SDK's reference server.

CrewAI speaks the protocol itself. These tests are what keeps that honest:
they run the calls CrewAI makes against the server the SDK ships, over every
transport. A scheduled workflow (``.github/workflows/mcp-conformance.yml``)
runs this file against the newest SDK release, so a protocol change shows up
as a red job instead of as a bug report.
"""

import asyncio
import base64

import pytest
import pytest_asyncio

from crewai.mcp.client import MCPClient
from crewai.mcp.transports.http import HTTPTransport
from crewai.mcp.transports.sse import SSETransport
from crewai.mcp.transports.stdio import StdioTransport
from crewai.mcp.types import (
    SUPPORTED_PROTOCOL_VERSIONS,
    ImageContent,
    TextContent,
)
from tests.mcp.servers import (
    BIG,
    LINE_SEPARATORS,
    NON_ASCII,
    PNG,
    REFERENCE_STDIO_COMMAND,
    reference_app,
    serve,
)


try:
    from mcp_types.version import KNOWN_PROTOCOL_VERSIONS as SDK_PROTOCOL_VERSIONS
except ModuleNotFoundError:
    # SDK 1.x keeps the list here.
    from mcp.shared.version import SUPPORTED_PROTOCOL_VERSIONS as SDK_PROTOCOL_VERSIONS


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])

# Revisions the SDK knows and CrewAI deliberately does not speak. A revision
# in neither list fails the test below: decide, then add it to one of them.
NOT_IMPLEMENTED = {
    # Replaces the `initialize` handshake with a per-request envelope and
    # `server/discover`. Servers still accept the handshake revisions.
    "2026-07-28",
}

TRANSPORTS = ["stdio", "streamable-http", "streamable-http-json", "sse"]


@pytest.fixture(params=TRANSPORTS)
def transport(request):
    if request.param == "stdio":
        command, *args = REFERENCE_STDIO_COMMAND
        yield StdioTransport(command=command, args=args)
    elif request.param == "sse":
        with serve(reference_app("sse")) as url:
            yield SSETransport(url=f"{url}/sse")
    else:
        with serve(reference_app(request.param)) as url:
            yield HTTPTransport(url=f"{url}/mcp")


@pytest_asyncio.fixture
async def client(transport):
    async with MCPClient(transport, max_retries=1) as connected:
        yield connected


def test_every_protocol_revision_the_sdk_knows_is_accounted_for():
    unknown = set(SDK_PROTOCOL_VERSIONS) - set(SUPPORTED_PROTOCOL_VERSIONS)
    assert unknown - NOT_IMPLEMENTED == set()


@pytest.mark.asyncio
async def test_handshake_settles_on_a_supported_version(client):
    assert client.transport.protocol_version in SUPPORTED_PROTOCOL_VERSIONS


@pytest.mark.asyncio
async def test_lists_tools_with_their_schemas(client):
    tools = {tool["name"]: tool for tool in await client.list_tools()}

    assert set(tools) == {
        "add",
        "book",
        "fail",
        "chatty",
        "big",
        "picture",
        "non_ascii",
        "separators",
    }
    assert tools["add"]["description"] == "Add two numbers."
    assert tools["add"]["original_name"] == "add"
    assert tools["add"]["inputSchema"]["required"] == ["a", "b"]
    assert tools["add"]["inputSchema"]["properties"]["a"]["type"] == "integer"


@pytest.mark.asyncio
async def test_calls_a_tool_with_arguments(client):
    assert await client.call_tool("add", {"a": 2, "b": 40}) == "42"


@pytest.mark.asyncio
async def test_a_tool_that_raises_answers_with_is_error(client):
    result = await client.call_tool_result("fail")

    assert result.is_error is True
    assert "boom" in result.content


@pytest.mark.asyncio
async def test_an_unknown_tool_answers_with_is_error(client):
    result = await client.call_tool_result("no_such_tool")

    assert result.is_error is True
    assert "no_such_tool" in result.content


@pytest.mark.asyncio
async def test_notifications_sent_during_a_call_do_not_disturb_its_answer(client):
    assert await client.call_tool("chatty", {"steps": 3}) == "done"


@pytest.mark.asyncio
async def test_a_large_result_arrives_whole(client):
    assert await client.call_tool("big") == BIG


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "text"), [("non_ascii", NON_ASCII), ("separators", LINE_SEPARATORS)]
)
async def test_text_arrives_as_the_server_sent_it(client, tool, text):
    assert await client.call_tool(tool) == text


@pytest.mark.asyncio
async def test_an_image_block_keeps_its_data(client):
    result = await client.session.call_tool("picture")

    (block,) = result.content
    assert isinstance(block, ImageContent)
    assert block.mimeType == "image/png"
    assert base64.b64decode(block.data) == PNG
    assert await client.call_tool("picture") == "[image: image/png]"


@pytest.mark.asyncio
async def test_lists_and_renders_prompts(client):
    (prompt,) = await client.list_prompts()
    assert prompt["name"] == "greet"
    assert prompt["description"] == "Greet someone."
    assert [(a.name, a.required) for a in prompt["arguments"]] == [("name", True)]

    rendered = await client.get_prompt("greet", {"name": "Ada"})
    (message,) = rendered["messages"]
    assert message["role"] == "user"
    assert isinstance(message["content"], TextContent)
    assert message["content"].text == "Say hello to Ada"


@pytest.mark.asyncio
async def test_calls_made_at_once_each_get_their_own_answer(client):
    answers = await asyncio.gather(
        *(client.call_tool("add", {"a": n, "b": 1}) for n in range(8))
    )

    assert answers == [str(n + 1) for n in range(8)]


@pytest.mark.asyncio
async def test_the_same_client_connects_again_after_disconnecting(transport):
    client = MCPClient(transport, max_retries=1)
    for _ in range(2):
        await client.connect()
        assert await client.call_tool("add", {"a": 1, "b": 1}) == "2"
        await client.disconnect()
        assert client.connected is False
