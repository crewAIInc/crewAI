"""Tests for MCP static tool filtering."""

from crewai.mcp.filters import StaticToolFilter, create_static_tool_filter


def test_empty_allowlist_allows_no_tools() -> None:
    """An explicit empty allowlist is a restriction, not "allow all"."""
    tool_filter = StaticToolFilter(allowed_tool_names=[])

    assert tool_filter({"name": "read_file"}) is False
    assert tool_filter({"name": "delete_file"}) is False


def test_none_allowlist_allows_all_unblocked_tools() -> None:
    tool_filter = StaticToolFilter(blocked_tool_names=["delete_file"])

    assert tool_filter({"name": "read_file"}) is True
    assert tool_filter({"name": "delete_file"}) is False


def test_allowlist_and_blocklist_precedence_unchanged() -> None:
    tool_filter = create_static_tool_filter(
        allowed_tool_names=["read_file", "write_file"],
        blocked_tool_names=["write_file"],
    )

    assert tool_filter({"name": "read_file"}) is True
    assert tool_filter({"name": "write_file"}) is False
    assert tool_filter({"name": "delete_file"}) is False
