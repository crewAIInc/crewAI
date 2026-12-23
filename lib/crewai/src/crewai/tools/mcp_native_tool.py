"""Native MCP tool wrapper for CrewAI agents.

This module provides a tool wrapper that creates a fresh MCP client for every
invocation, ensuring safe parallel execution even when the same tool is called
concurrently by the executor.
"""

import asyncio
from collections.abc import Callable, Coroutine
import contextvars
import json
from typing import Any

from pydantic import BaseModel, Field

from crewai.mcp.content import content_blocks_to_text, validate_resource_uri
from crewai.mcp.filters import ResourceFilter, apply_mcp_filter_async
from crewai.tools import BaseTool
from crewai.tools.tool_failure import ToolFailure, ToolFailureReason


def _run_mcp_coro(
    coro_factory: Callable[[], Coroutine[Any, Any, Any]], error_prefix: str
) -> Any:
    """Execute an async MCP coroutine cleanly from sync or async contexts."""
    try:
        try:
            asyncio.get_running_loop()

            import concurrent.futures

            ctx = contextvars.copy_context()
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(ctx.run, lambda: asyncio.run(coro_factory()))
                return future.result()
        except RuntimeError:
            return asyncio.run(coro_factory())
    except Exception as e:
        raise RuntimeError(f"{error_prefix}: {e!s}") from e


class _EmptyResourceInput(BaseModel):
    """Empty argument schema for listing MCP resources."""


class _ReadMCPResourceInput(BaseModel):
    """Argument schema for reading an MCP resource by URI."""

    uri: str = Field(..., description="The URI of the MCP resource to read.")


class MCPNativeTool(BaseTool):
    """Native MCP tool that creates a fresh client per invocation.

    A ``client_factory`` callable produces an independent ``MCPClient`` +
    transport for every ``_run_async`` call.  This guarantees that parallel
    invocations -- whether of the *same* tool or *different* tools from the
    same server -- never share mutable connection state (which would cause
    anyio cancel-scope errors).
    """

    def __init__(
        self,
        client_factory: Callable[[], Any],
        tool_name: str,
        tool_schema: dict[str, Any],
        server_name: str,
        original_tool_name: str | None = None,
        server_reference: str | None = None,
    ) -> None:
        """Initialize native MCP tool.

        Args:
            client_factory: Zero-arg callable that returns a new MCPClient.
            tool_name: Name of the tool (may be prefixed).
            tool_schema: Schema information for the tool.
            server_name: Name of the MCP server for prefixing.
            original_tool_name: Original name of the tool on the MCP server.
            server_reference: Identifier the server was requested by, when it
                was not requested by URL -- currently the AMP slug.
        """
        prefixed_name = f"{server_name}_{tool_name}"

        args_schema = tool_schema.get("args_schema")

        kwargs = {
            "name": prefixed_name,
            "description": tool_schema.get(
                "description", f"Tool {tool_name} from {server_name}"
            ),
        }

        if args_schema is not None:
            kwargs["args_schema"] = args_schema

        super().__init__(**kwargs)

        self._client_factory = client_factory
        self._original_tool_name = original_tool_name or tool_name
        self._server_name = server_name
        self._server_reference = server_reference

    @property
    def original_tool_name(self) -> str:
        """Get the original tool name."""
        return self._original_tool_name

    @property
    def server_reference(self) -> str | None:
        """Get the identifier the server was requested by, if any."""
        return self._server_reference

    @property
    def server_name(self) -> str:
        """Get the server name."""
        return self._server_name

    def _run(self, **kwargs: Any) -> Any:
        """Execute tool using the MCP client session.

        Args:
            **kwargs: Arguments to pass to the MCP tool.

        Returns:
            The tool's text result, or a :class:`ToolFailure` when the server
            answered with ``isError: true``.
        """
        return _run_mcp_coro(
            lambda: self._run_async(**kwargs),
            f"Error executing MCP tool {self.original_tool_name}",
        )

    async def _run_async(self, **kwargs: Any) -> Any:
        """Async implementation of tool execution.

        A fresh ``MCPClient`` is created for every invocation so that
        concurrent calls never share transport or session state.

        Args:
            **kwargs: Arguments to pass to the MCP tool.

        Returns:
            The tool's text result, or a :class:`ToolFailure` when the server
            answered with ``isError: true``.
        """
        client = self._client_factory()
        await client.connect()

        try:
            tool_result = await client.call_tool_result(self.original_tool_name, kwargs)
        finally:
            await client.disconnect()

        content = self._extract_content(tool_result.content)

        if tool_result.is_error:
            # isError rides on an otherwise successful response; without this
            # the agent cannot tell it apart from a real result.
            return ToolFailure(
                message=content,
                reason=ToolFailureReason.MCP_ERROR,
                details={
                    "server": self._server_name,
                    "tool": self._original_tool_name,
                },
            )

        return content

    @staticmethod
    def _extract_content(result: Any) -> str:
        """Flatten an MCP result payload into the text the agent sees."""
        if isinstance(result, str):
            return result

        if hasattr(result, "content") and result.content:
            return content_blocks_to_text(result.content)

        return str(result)


class MCPNativeListResourcesTool(BaseTool):
    """Tool that lists filtered MCP resources and URI templates on demand."""

    def __init__(
        self,
        client_factory: Callable[[], Any],
        server_name: str,
        resource_filter: ResourceFilter | None = None,
        agent: Any = None,
    ) -> None:
        super().__init__(
            name=f"{server_name}_list_mcp_resources",
            description=(
                f"List available MCP resources and URI templates from {server_name}."
            ),
            args_schema=_EmptyResourceInput,
        )
        self._client_factory = client_factory
        self._server_name = server_name
        self._resource_filter = resource_filter
        self._agent = agent

    def _run(self, **_kwargs: Any) -> str:
        return str(
            _run_mcp_coro(
                self._run_async,
                f"Error listing MCP resources for {self._server_name}",
            )
        )

    async def _run_async(self) -> str:
        client = self._client_factory()
        await client.connect()
        try:
            resources = await client.list_resources()
            templates = await client.list_resource_templates()
        finally:
            await client.disconnect()

        filtered_resources = [
            item
            for item in resources
            if await apply_mcp_filter_async(
                self._resource_filter, item, self._agent, self._server_name
            )
        ]
        filtered_templates = [
            item
            for item in templates
            if await apply_mcp_filter_async(
                self._resource_filter, item, self._agent, self._server_name
            )
        ]
        return json.dumps(
            {
                "resources": filtered_resources,
                "resourceTemplates": filtered_templates,
            },
            indent=2,
            ensure_ascii=False,
        )


class MCPNativeReadResourceTool(BaseTool):
    """Tool that validates policy and reads an MCP resource by URI."""

    def __init__(
        self,
        client_factory: Callable[[], Any],
        server_name: str,
        description: str,
        resource_filter: ResourceFilter | None = None,
        agent: Any = None,
    ) -> None:
        super().__init__(
            name=f"{server_name}_read_mcp_resource",
            description=description,
            args_schema=_ReadMCPResourceInput,
        )
        self._client_factory = client_factory
        self._server_name = server_name
        self._resource_filter = resource_filter
        self._agent = agent

    def _run(self, uri: str) -> Any:
        return _run_mcp_coro(
            lambda: self._run_async(uri),
            f"Error reading MCP resource from {self._server_name}",
        )

    async def _run_async(self, uri: str) -> Any:
        try:
            cleaned = str(validate_resource_uri(uri))
        except ValueError as e:
            return ToolFailure(
                message=str(e),
                reason=ToolFailureReason.INVALID_INPUT,
                code="invalid_resource_uri",
                details={"server": self._server_name, "uri": uri},
            )

        if not await apply_mcp_filter_async(
            self._resource_filter,
            {"uri": cleaned},
            self._agent,
            self._server_name,
        ):
            return ToolFailure(
                message=f"Access to MCP resource URI {cleaned!r} is denied by resource_filter.",
                reason=ToolFailureReason.TOOL_REPORTED,
                code="resource_access_denied",
                details={"server": self._server_name, "uri": cleaned},
            )

        client = self._client_factory()
        await client.connect()
        try:
            result = await client.read_resource(cleaned)
        finally:
            await client.disconnect()

        return result.get("text", "")
