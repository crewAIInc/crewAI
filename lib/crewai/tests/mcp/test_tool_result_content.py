"""MCP tool results must reach the agent with every content block."""

import asyncio
from typing import Any

import pytest

from crewai.mcp import types as mcp_types
from crewai.mcp.client import MCPClient
from crewai.mcp.content import content_blocks_to_text
from crewai.mcp.transports.http import HTTPTransport
from crewai.tools.mcp_native_tool import MCPNativeTool
from crewai.tools.mcp_tool_wrapper import MCPToolWrapper
from tests.mcp.servers import (
    Reply,
    Request,
    ScriptedServer,
    json_reply,
    minimal_mcp,
    result,
    serve,
)


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])


THREE_TEXT_BLOCKS = mcp_types.CallToolResult(
    content=[
        mcp_types.TextContent(type="text", text=text)
        for text in ("first", "second", "third")
    ]
)

MIXED_BLOCKS = mcp_types.CallToolResult(
    content=[
        mcp_types.TextContent(type="text", text="chart below"),
        mcp_types.ImageContent(type="image", data="iVBORw0KGgo=", mimeType="image/png"),
        mcp_types.EmbeddedResource(
            type="resource",
            resource=mcp_types.BlobResourceContents(
                uri="file:///report.pdf", blob="JVBERi0="
            ),
        ),
    ]
)


def _server_answering(tool_result: mcp_types.CallToolResult) -> ScriptedServer:
    answer = tool_result.model_dump(mode="json", by_alias=True, exclude_none=True)

    def respond(request: Request) -> Reply:
        if request.json and request.json.get("method") == "tools/call":
            return json_reply(result(request, answer))
        return minimal_mcp(request)

    return ScriptedServer(respond)


def _via_client(tool_result: mcp_types.CallToolResult) -> str:
    """MCPClient, which feeds MCPNativeTool on the MCPServerConfig path."""

    async def call(url: str) -> str:
        async with MCPClient(HTTPTransport(url=f"{url}/mcp")) as client:
            return await client.call_tool("search", {})

    with serve(_server_answering(tool_result)) as url:
        return asyncio.run(call(url))


def _via_tool_wrapper(tool_result: mcp_types.CallToolResult) -> Any:
    """MCPToolWrapper, used for plain https:// MCP server URLs."""
    with serve(_server_answering(tool_result)) as url:
        tool = MCPToolWrapper(
            mcp_server_params={"url": f"{url}/mcp"},
            tool_name="search",
            tool_schema={"description": "search"},
            server_name="demo",
        )
        return tool.run()


CALL_PATHS = pytest.mark.parametrize(
    "call_tool",
    [_via_client, _via_tool_wrapper, MCPNativeTool._extract_content],
    ids=["mcp_client", "tool_wrapper", "native_tool_extract"],
)


@CALL_PATHS
def test_every_text_block_reaches_the_agent(call_tool: Any) -> None:
    """All text blocks are kept, in order, not just the first one."""
    assert call_tool(THREE_TEXT_BLOCKS) == "first\nsecond\nthird"


@CALL_PATHS
def test_non_text_blocks_become_placeholders(call_tool: Any) -> None:
    """Image and blob blocks become placeholders without their base64 data."""
    assert call_tool(MIXED_BLOCKS) == (
        "chart below\n[image: image/png]\n[resource: file:///report.pdf]"
    )


def test_remaining_block_types() -> None:
    """Audio and resource links get placeholders; embedded text is kept."""
    blocks = [
        mcp_types.AudioContent(type="audio", data="UklGRg==", mimeType="audio/wav"),
        mcp_types.ResourceLink(
            type="resource_link", uri="file:///notes.md", name="notes"
        ),
        mcp_types.EmbeddedResource(
            type="resource",
            resource=mcp_types.TextResourceContents(
                uri="file:///inline.txt", text="inline text"
            ),
        ),
    ]
    assert content_blocks_to_text(blocks) == (
        "[audio: audio/wav]\n[resource_link: file:///notes.md]\ninline text"
    )
