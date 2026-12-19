"""MCP Tool Wrapper for on-demand MCP server connections."""

import asyncio
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Any

from crewai.mcp.content import content_blocks_to_text
from crewai.tools import BaseTool


MCP_CONNECTION_TIMEOUT = 15
MCP_TOOL_EXECUTION_TIMEOUT = 60
MCP_DISCOVERY_TIMEOUT = 15
MCP_MAX_RETRIES = 3


class MCPToolWrapper(BaseTool):
    """Lightweight wrapper for MCP tools that connects on-demand."""

    def __init__(
        self,
        mcp_server_params: dict[str, Any],
        tool_name: str,
        tool_schema: dict[str, Any],
        server_name: str,
    ):
        """Initialize the MCP tool wrapper.

        Args:
            mcp_server_params: Parameters for connecting to the MCP server
            tool_name: Original name of the tool on the MCP server
            tool_schema: Schema information for the tool
            server_name: Name of the MCP server for prefixing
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

        self._mcp_server_params = mcp_server_params
        self._original_tool_name = tool_name
        self._server_name = server_name

    @property
    def mcp_server_params(self) -> dict[str, Any]:
        """Get the MCP server parameters."""
        return self._mcp_server_params

    @property
    def original_tool_name(self) -> str:
        """Get the original tool name."""
        return self._original_tool_name

    @property
    def server_name(self) -> str:
        """Get the server name."""
        return self._server_name

    def _run(self, **kwargs: Any) -> str:
        """Connect to MCP server and execute tool.

        When an event loop is already running in this thread, the call runs
        on a worker thread and blocks that loop until it returns, which can
        take several minutes with timeouts and retries. Anything the MCP
        exchange needs from the caller's loop, such as an in-process server
        or a sampling callback, cannot run in the meantime. Async callers
        should use ``await tool.arun(...)`` instead.

        Args:
            **kwargs: Arguments to pass to the MCP tool

        Returns:
            Result from the MCP tool execution
        """
        try:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self._run_async(**kwargs))

            # The caller's loop cannot advance while this synchronous call waits.
            with ThreadPoolExecutor(max_workers=1) as executor:
                ctx = copy_context()
                return executor.submit(
                    ctx.run, asyncio.run, self._run_async(**kwargs)
                ).result()
        except asyncio.TimeoutError:
            return f"MCP tool '{self.original_tool_name}' timed out after {MCP_TOOL_EXECUTION_TIMEOUT} seconds"
        except Exception as e:
            return f"Error executing MCP tool {self.original_tool_name}: {e!s}"

    async def _arun(self, **kwargs: Any) -> str:
        """Execute the tool on the caller's event loop without blocking it."""
        try:
            return await self._run_async(**kwargs)
        except asyncio.TimeoutError:
            return f"MCP tool '{self.original_tool_name}' timed out after {MCP_TOOL_EXECUTION_TIMEOUT} seconds"
        except Exception as e:
            return f"Error executing MCP tool {self.original_tool_name}: {e!s}"

    async def _run_async(self, **kwargs: Any) -> str:
        """Async implementation of MCP tool execution with timeouts and retry logic."""
        return await self._retry_with_exponential_backoff(
            self._execute_tool_with_timeout, **kwargs
        )

    async def _retry_with_exponential_backoff(
        self, operation_func: Callable[..., Coroutine[Any, Any, str]], **kwargs: Any
    ) -> str:
        """Retry operation with exponential backoff, avoiding try-except in loop for performance."""
        last_error = None

        for attempt in range(MCP_MAX_RETRIES):
            result, error, should_retry = await self._execute_single_attempt(
                operation_func, **kwargs
            )

            if result is not None:
                return result

            if not should_retry:
                return error

            last_error = error
            if attempt < MCP_MAX_RETRIES - 1:
                wait_time = 2**attempt  # Exponential backoff
                await asyncio.sleep(wait_time)

        return (
            f"MCP tool execution failed after {MCP_MAX_RETRIES} attempts: {last_error}"
        )

    async def _execute_single_attempt(
        self, operation_func: Callable[..., Coroutine[Any, Any, str]], **kwargs: Any
    ) -> tuple[str | None, str, bool]:
        """Execute single operation attempt and return (result, error_message, should_retry)."""
        try:
            result = await operation_func(**kwargs)
            return result, "", False

        except ImportError:
            return (
                None,
                "MCP library not available. Please install with: pip install mcp",
                False,
            )

        except asyncio.TimeoutError:
            return (
                None,
                f"Connection timed out after {MCP_TOOL_EXECUTION_TIMEOUT} seconds",
                True,
            )

        except Exception as e:
            error_str = str(e).lower()

            if "authentication" in error_str or "unauthorized" in error_str:
                return None, f"Authentication failed for MCP server: {e!s}", False
            if "not found" in error_str:
                return (
                    None,
                    f"Tool '{self.original_tool_name}' not found on MCP server",
                    False,
                )
            if "connection" in error_str or "network" in error_str:
                return None, f"Network connection failed: {e!s}", True
            if "json" in error_str or "parsing" in error_str:
                return None, f"Server response parsing error: {e!s}", True
            return None, f"MCP execution error: {e!s}", False

    async def _execute_tool_with_timeout(self, **kwargs: Any) -> str:
        """Execute tool with timeout wrapper."""
        return await asyncio.wait_for(
            self._execute_tool(**kwargs), timeout=MCP_TOOL_EXECUTION_TIMEOUT
        )

    async def _execute_tool(self, **kwargs: Any) -> str:
        """Execute the actual MCP tool call."""
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        server_url = self.mcp_server_params["url"]

        try:

            async def _do_mcp_call() -> str:
                async with streamablehttp_client(
                    server_url, terminate_on_close=True
                ) as (read, write, _):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        result = await session.call_tool(
                            self.original_tool_name, kwargs
                        )

                        if result.content:
                            return content_blocks_to_text(result.content)
                        return str(result)

            return await asyncio.wait_for(
                _do_mcp_call(), timeout=MCP_TOOL_EXECUTION_TIMEOUT
            )

        except asyncio.CancelledError as e:
            raise asyncio.TimeoutError("MCP operation was cancelled") from e
        except Exception as e:
            if e.__cause__ is not None:
                raise asyncio.TimeoutError(
                    f"MCP connection error: {e.__cause__}"
                ) from e.__cause__

            if "TaskGroup" in str(e) or "unhandled errors" in str(e):
                raise asyncio.TimeoutError(f"MCP connection error: {e}") from e
            raise
