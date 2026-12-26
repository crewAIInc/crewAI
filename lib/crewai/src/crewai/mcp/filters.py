"""Tool filtering support for MCP servers.

This module provides utilities for filtering tools from MCP servers,
including static allow/block lists and dynamic context-aware filtering.
"""

from collections.abc import Awaitable, Callable
import inspect
import logging
import re
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


class ToolFilterContext(BaseModel):
    """Context for dynamic tool filtering.

    This context is passed to dynamic tool filters to provide
    information about the agent, run context, and server.
    """

    agent: Any = Field(..., description="The agent requesting tools.")
    server_name: str = Field(..., description="Name of the MCP server.")
    run_context: dict[str, Any] | None = Field(
        default=None,
        description="Optional run context for additional filtering logic.",
    )


ToolFilter = (
    Callable[[ToolFilterContext, dict[str, Any]], bool | Awaitable[bool]]
    | Callable[[dict[str, Any]], bool | Awaitable[bool]]
)


class StaticToolFilter:
    """Static tool filter with allow/block lists.

    This filter provides simple allow/block list filtering based on
    tool names. Useful for restricting which tools are available
    from an MCP server.

    Example:
        ```python
        filter = StaticToolFilter(
            allowed_tool_names=["read_file", "write_file"],
            blocked_tool_names=["delete_file"],
        )
        ```
    """

    def __init__(
        self,
        allowed_tool_names: list[str] | None = None,
        blocked_tool_names: list[str] | None = None,
    ) -> None:
        """Initialize static tool filter.

        Args:
            allowed_tool_names: List of tool names to allow. If None,
                all tools are allowed (unless blocked).
            blocked_tool_names: List of tool names to block. Blocked tools
                take precedence over allowed tools.
        """
        self.allowed_tool_names = set(allowed_tool_names or [])
        self.blocked_tool_names = set(blocked_tool_names or [])

    def __call__(self, tool: dict[str, Any]) -> bool:
        """Filter tool based on allow/block lists.

        Args:
            tool: Tool definition dictionary with at least 'name' key.

        Returns:
            True if tool should be included, False otherwise.
        """
        tool_name = tool.get("name", "")

        # Blocked tools take precedence over allowed tools
        if self.blocked_tool_names and tool_name in self.blocked_tool_names:
            return False

        if self.allowed_tool_names:
            return tool_name in self.allowed_tool_names

        return True


def create_static_tool_filter(
    allowed_tool_names: list[str] | None = None,
    blocked_tool_names: list[str] | None = None,
) -> Callable[[dict[str, Any]], bool]:
    """Create a static tool filter function.

    This is a convenience function for creating static tool filters
    with allow/block lists.

    Args:
        allowed_tool_names: List of tool names to allow. If None,
            all tools are allowed (unless blocked).
        blocked_tool_names: List of tool names to block. Blocked tools
            take precedence over allowed tools.

    Returns:
        Tool filter function that returns True for allowed tools.

    Example:
        ```python
        filter_fn = create_static_tool_filter(
            allowed_tool_names=["read_file", "write_file"],
            blocked_tool_names=["delete_file"],
        )

        # Use in MCPServerStdio
        mcp_server = MCPServerStdio(
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem"],
            tool_filter=filter_fn,
        )
        ```
    """
    return StaticToolFilter(
        allowed_tool_names=allowed_tool_names,
        blocked_tool_names=blocked_tool_names,
    )


def create_dynamic_tool_filter(
    filter_func: Callable[[ToolFilterContext, dict[str, Any]], bool | Awaitable[bool]],
) -> Callable[[ToolFilterContext, dict[str, Any]], bool | Awaitable[bool]]:
    """Create a dynamic tool filter function.

    This function wraps a dynamic filter function that has access
    to the tool filter context (agent, server, run context).

    Args:
        filter_func: Function that takes (context, tool) and returns bool.

    Returns:
        Tool filter function that can be used with MCP server configs.

    Example:
        ```python
        async def context_aware_filter(
            context: ToolFilterContext, tool: dict[str, Any]
        ) -> bool:
            # Block dangerous tools for code reviewers
            if context.agent.role == "Code Reviewer":
                if tool["name"].startswith("danger_"):
                    return False
            return True


        filter_fn = create_dynamic_tool_filter(context_aware_filter)

        mcp_server = MCPServerStdio(
            command="python", args=["server.py"], tool_filter=filter_fn
        )
        ```
    """
    return filter_func


ResourceFilter = (
    Callable[[ToolFilterContext, dict[str, Any]], bool | Awaitable[bool]]
    | Callable[[dict[str, Any]], bool | Awaitable[bool]]
)


_URI_TEMPLATE_EXPR_RE = re.compile(r"\{(\+?[A-Za-z0-9_.,:*%]+)\}")


def _compile_uri_entry(entry: str) -> re.Pattern[str] | None:
    """Compile an RFC 6570 URI template into a fullmatch regex, or None for exact URIs."""
    matches = list(_URI_TEMPLATE_EXPR_RE.finditer(entry))
    if not matches:
        return None

    parts: list[str] = []
    pos = 0
    for match in matches:
        parts.append(re.escape(entry[pos : match.start()]))
        expr = match.group(1)
        if expr.startswith("+"):
            parts.append(r"[^?#]+")
        else:
            parts.append(r"[^/?#]+")
        pos = match.end()
    parts.append(re.escape(entry[pos:]))
    return re.compile("".join(parts))


def _split_uri_matchers(
    uris: set[str],
) -> tuple[set[str], tuple[re.Pattern[str], ...]]:
    """Separate literal URIs from compiled URI-template regex patterns."""
    exact: set[str] = set()
    patterns: list[re.Pattern[str]] = []
    for entry in uris:
        compiled = _compile_uri_entry(entry)
        if compiled is None:
            exact.add(entry)
        else:
            patterns.append(compiled)
    return exact, tuple(patterns)


def _matches_any_uri(
    uri: str,
    exact: set[str],
    patterns: tuple[re.Pattern[str], ...],
) -> bool:
    """Return True if uri matches any exact rule or compiled template pattern."""
    if uri in exact:
        return True
    return any(pattern.fullmatch(uri) is not None for pattern in patterns)


class StaticResourceFilter:
    """Static resource filter enforcing scheme and URI allow/block lists.

    Evaluated both when discovering resources/templates and before executing
    ``read_resource`` calls so runtime URI arguments cannot bypass policy.
    """

    def __init__(
        self,
        allowed_uris: list[str] | None = None,
        blocked_uris: list[str] | None = None,
        allowed_schemes: list[str] | None = None,
    ) -> None:
        """Initialize static resource filter.

        Args:
            allowed_uris: Exact URIs or RFC 6570 URI templates to allow. If None,
                all URIs not explicitly blocked (and matching ``allowed_schemes``)
                are permitted.
            blocked_uris: Exact URIs or RFC 6570 URI templates to block. Takes
                precedence over ``allowed_uris``.
            allowed_schemes: Optional URI schemes to allow (e.g. ``["docs", "config"]``).
        """
        self.allowed_uris = set(allowed_uris or [])
        self.blocked_uris = set(blocked_uris or [])
        self._exact_allowed, self._allowed_patterns = _split_uri_matchers(
            self.allowed_uris
        )
        self._exact_blocked, self._blocked_patterns = _split_uri_matchers(
            self.blocked_uris
        )
        self.allowed_schemes: set[str] | None = (
            {scheme.lower() for scheme in allowed_schemes}
            if allowed_schemes is not None
            else None
        )

    def __call__(self, resource: dict[str, Any]) -> bool:
        """Return whether a resource, template, or read target URI is allowed."""
        uri = str(resource.get("uri") or resource.get("uriTemplate") or "")

        if self.blocked_uris:
            base_uri = uri.split("#", 1)[0].split("?", 1)[0]
            if _matches_any_uri(uri, self._exact_blocked, self._blocked_patterns) or (
                base_uri != uri
                and _matches_any_uri(
                    base_uri, self._exact_blocked, self._blocked_patterns
                )
            ):
                return False

        if self.allowed_schemes is not None:
            scheme = urlparse(uri).scheme.lower()
            if scheme not in self.allowed_schemes:
                return False

        if self.allowed_uris:
            return _matches_any_uri(uri, self._exact_allowed, self._allowed_patterns)

        return True


def create_static_resource_filter(
    allowed_uris: list[str] | None = None,
    blocked_uris: list[str] | None = None,
    allowed_schemes: list[str] | None = None,
) -> StaticResourceFilter:
    """Create a static filter for MCP resources and URI templates.

    Args:
        allowed_uris: Exact URIs or URI templates to allow.
        blocked_uris: Exact URIs or URI templates to block (takes precedence).
        allowed_schemes: Permitted URI schemes (e.g. ``["docs", "config"]``).

    Returns:
        Callable filter compatible with ``resource_filter``.
    """
    return StaticResourceFilter(
        allowed_uris=allowed_uris,
        blocked_uris=blocked_uris,
        allowed_schemes=allowed_schemes,
    )


def _invoke_mcp_filter(
    filter_fn: ToolFilter | ResourceFilter,
    item: dict[str, Any],
    agent: Any,
    server_name: str,
    run_context: dict[str, Any] | None = None,
) -> bool | Awaitable[bool]:
    """Invoke a 1-arg or 2-arg MCP filter without coercing its return value."""
    try:
        context = ToolFilterContext(
            agent=agent,
            server_name=server_name,
            run_context=run_context,
        )
        return filter_fn(context, item)  # type: ignore[call-arg, arg-type]
    except (TypeError, AttributeError):
        return filter_fn(item)  # type: ignore[call-arg, arg-type]


def apply_mcp_filter(
    filter_fn: ToolFilter | ResourceFilter | None,
    item: dict[str, Any],
    agent: Any,
    server_name: str,
    run_context: dict[str, Any] | None = None,
) -> bool:
    """Evaluate a synchronous static or dynamic MCP filter.

    Fails closed (returning ``False``) if the filter returns an awaitable,
    preventing unawaited coroutines from evaluating truthy.
    """
    if not callable(filter_fn):
        return True

    result = _invoke_mcp_filter(filter_fn, item, agent, server_name, run_context)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        logger.warning(
            "Async MCP filter %r called in synchronous context for server %s; denying access.",
            filter_fn,
            server_name,
        )
        return False
    return bool(result)


async def apply_mcp_filter_async(
    filter_fn: ToolFilter | ResourceFilter | None,
    item: dict[str, Any],
    agent: Any,
    server_name: str,
    run_context: dict[str, Any] | None = None,
) -> bool:
    """Evaluate a synchronous or asynchronous MCP filter against a tool or resource."""
    if not callable(filter_fn):
        return True

    result = _invoke_mcp_filter(filter_fn, item, agent, server_name, run_context)
    if inspect.isawaitable(result):
        return bool(await result)
    return bool(result)
