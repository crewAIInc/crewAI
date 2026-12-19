from types import SimpleNamespace
from typing import Any

import pytest

from crewai.mcp.client import MCPClient
from crewai.mcp.transports.stdio import StdioTransport


SCHEMA = {"type": "object", "properties": {"ticket_id": {"type": "string"}}}


class PagedSession:
    """Fake MCP session that serves tools/list in two pages."""

    def __init__(self) -> None:
        self.cursors: list[str | None] = []

    async def list_tools(self, params: Any = None) -> Any:
        cursor = params.cursor if params is not None else None
        self.cursors.append(cursor)
        if cursor is None:
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="search-tickets", description="", inputSchema=SCHEMA
                    )
                ],
                nextCursor="page-2",
            )
        if cursor == "page-2":
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="get-ticket", description="", inputSchema=SCHEMA
                    )
                ],
                nextCursor=None,
            )
        raise ValueError(f"Unexpected cursor: {cursor}")


class CyclingSession:
    """Fake MCP session whose server keeps returning the same cursor."""

    async def list_tools(self, params: Any = None) -> Any:
        return SimpleNamespace(
            tools=[SimpleNamespace(name="loop", description="", inputSchema=SCHEMA)],
            nextCursor="again",
        )


@pytest.mark.asyncio
async def test_list_tools_stops_when_server_repeats_cursor():
    client = MCPClient(StdioTransport(command="python", args=["server.py"]))
    client._session = CyclingSession()

    with pytest.raises(RuntimeError, match="repeated tools/list cursor"):
        await client._list_tools_impl()


@pytest.mark.asyncio
async def test_list_tools_includes_tools_from_every_page():
    client = MCPClient(StdioTransport(command="python", args=["server.py"]))
    session = PagedSession()
    client._session = session

    tools = await client._list_tools_impl()

    assert session.cursors == [None, "page-2"]
    names = [tool["original_name"] for tool in tools]
    assert names == ["search-tickets", "get-ticket"]
