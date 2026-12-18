"""Regression tests for MCPClient._clean_tool_arguments (issue #10487)."""

from crewai.mcp.client import MCPClient
from crewai.mcp.transports.stdio import StdioTransport


def _client() -> MCPClient:
    return MCPClient(StdioTransport(command="python", args=["server.py"]))


def test_sources_list_of_strings_is_passed_through_unchanged() -> None:
    cleaned = _client()._clean_tool_arguments(
        {"query": "llm agents", "sources": ["arxiv", "github"]}
    )
    assert cleaned == {"query": "llm agents", "sources": ["arxiv", "github"]}


def test_nested_sources_list_of_strings_is_passed_through_unchanged() -> None:
    cleaned = _client()._clean_tool_arguments(
        {"options": {"sources": ["web"]}, "filters": [{"sources": ["arxiv"]}]}
    )
    assert cleaned == {
        "options": {"sources": ["web"]},
        "filters": [{"sources": ["arxiv"]}],
    }


def test_sources_list_of_objects_is_passed_through_unchanged() -> None:
    cleaned = _client()._clean_tool_arguments({"sources": [{"type": "web"}]})
    assert cleaned == {"sources": [{"type": "web"}]}


def test_none_values_are_still_removed() -> None:
    cleaned = _client()._clean_tool_arguments(
        {"query": "llm agents", "limit": None, "sources": ["web", None]}
    )
    assert cleaned == {"query": "llm agents", "sources": ["web"]}
