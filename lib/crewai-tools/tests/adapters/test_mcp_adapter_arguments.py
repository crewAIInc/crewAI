from datetime import date
from unittest.mock import Mock

from crewai_tools.adapters.mcp_adapter import CrewAIToolAdapter
from mcp.types import CallToolResult, Tool
import pytest


def test_mcp_tool_omits_missing_or_null_optional_string() -> None:
    tool = Tool(
        name="greet",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "nickname": {"type": "string"},
            },
            "required": ["name"],
        },
    )
    call = Mock(return_value=CallToolResult(content=[]))
    greet = CrewAIToolAdapter().adapt(call, tool)

    greet.run(name="Ada")
    call.assert_called_once_with({"name": "Ada"})

    call.reset_mock()
    greet.to_structured_tool().invoke({"name": "Ada", "nickname": None})
    call.assert_called_once_with({"name": "Ada"})


def test_mcp_tool_preserves_required_and_nullable_arguments() -> None:
    tool = Tool(
        name="find",
        inputSchema={
            "type": "object",
            "properties": {
                "q": {"type": "string"},
                "cursor": {"type": ["string", "null"], "default": None},
                "limit": {"type": "integer", "default": 10},
                "group": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "sort": {"type": "string"},
            },
            "required": ["q", "cursor"],
        },
    )
    call = Mock(return_value=CallToolResult(content=[]))
    find = CrewAIToolAdapter().adapt(call, tool)

    find.run(q="x", group=None)

    call.assert_called_once_with({"q": "x", "cursor": None, "group": None, "limit": 10})


@pytest.mark.asyncio
async def test_mcp_tool_omits_only_invalid_nulls_in_array_items() -> None:
    tool = Tool(
        name="lookup",
        inputSchema={
            "type": "object",
            "properties": {
                "people": {"type": "array", "items": {"$ref": "#/$defs/person"}},
            },
            "$defs": {
                "person": {
                    "type": "object",
                    "properties": {
                        "_id": {"type": "string"},
                        "nickname": {"type": "string"},
                        "cursor": {"type": ["string", "null"], "default": None},
                    },
                    "required": ["_id", "cursor"],
                },
            },
        },
    )
    call = Mock(return_value=CallToolResult(content=[]))
    lookup = CrewAIToolAdapter().adapt(call, tool).to_structured_tool()

    await lookup.ainvoke({"people": [{"_id": "1"}, {"_id": "2", "nickname": "Addie"}]})

    call.assert_called_once_with(
        {
            "people": [
                {"_id": "1", "cursor": None},
                {"_id": "2", "nickname": "Addie", "cursor": None},
            ]
        }
    )


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_mcp_tool_omits_invalid_nulls_in_an_optional_object(keyword: str) -> None:
    address = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "street": {"type": "string"},
            "note": {"type": ["string", "null"]},
        },
        "required": ["city"],
    }
    tool = Tool(
        name="ship",
        inputSchema={
            "type": "object",
            "properties": {"address": {keyword: [address, {"type": "null"}]}},
        },
    )
    call = Mock(return_value=CallToolResult(content=[]))
    ship = CrewAIToolAdapter().adapt(call, tool)

    ship.run(address={"city": "Oslo", "street": None, "note": None})
    call.assert_called_once_with({"address": {"city": "Oslo", "note": None}})

    call.reset_mock()
    ship.run(address=None)
    call.assert_called_once_with({"address": None})


def test_mcp_tool_leaves_patterns_dates_and_map_entries_alone() -> None:
    tool = Tool(
        name="book",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "pattern": r"^\p{L}+$"},
                "day": {"type": "string", "format": "date"},
                "tags": {"type": "object", "additionalProperties": {"type": "string"}},
                "nickname": {"type": "string"},
            },
            "required": ["name"],
        },
    )
    call = Mock(return_value=CallToolResult(content=[]))
    book = CrewAIToolAdapter().adapt(call, tool)

    book.run(name="Ada", day="2026-12-28", tags={"x": None})

    call.assert_called_once_with(
        {"name": "Ada", "day": date(2026, 12, 28), "tags": {"x": None}}
    )
