"""Tests for MCPToolWrapper cancellation and timeout handling."""

import asyncio
from collections.abc import Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from crewai.tools.mcp_tool_wrapper import MCPToolWrapper
import mcp.types as mcp_types
import pytest


def _make_wrapper() -> MCPToolWrapper:
    return MCPToolWrapper(
        mcp_server_params={"url": "https://mcp.example.test/mcp"},
        tool_name="search",
        tool_schema={"description": "search"},
        server_name="demo",
    )


@contextmanager
def _patch_mcp_session(
    call_tool: Callable[..., Coroutine[Any, Any, mcp_types.CallToolResult]],
) -> Iterator[None]:
    @asynccontextmanager
    async def fake_streamablehttp_client(*_args: Any, **_kwargs: Any) -> Any:
        yield (None, None, None)

    session = MagicMock(initialize=AsyncMock(), call_tool=call_tool)
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)

    with (
        patch(
            "mcp.client.streamable_http.streamablehttp_client",
            fake_streamablehttp_client,
        ),
        patch("mcp.ClientSession", return_value=session),
    ):
        yield


@pytest.mark.asyncio
async def test_cancelled_execution_propagates_without_retry() -> None:
    """External task cancellation propagates CancelledError without retrying."""
    tool = _make_wrapper()
    started = asyncio.Event()
    attempts = 0

    async def hanging_call_tool(
        *_args: Any, **_kwargs: Any
    ) -> mcp_types.CallToolResult:
        nonlocal attempts
        attempts += 1
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    with _patch_mcp_session(hanging_call_tool):
        task = asyncio.create_task(tool._run_async(query="test"))
        await started.wait()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    assert attempts == 1


@pytest.mark.asyncio
async def test_timeout_still_retries_and_succeeds() -> None:
    """Genuine wait_for timeouts still trigger retry logic."""
    tool = _make_wrapper()
    attempts = 0

    async def slow_then_ok_call_tool(
        *_args: Any, **_kwargs: Any
    ) -> mcp_types.CallToolResult:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await asyncio.Event().wait()
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text="ok")]
        )

    with (
        patch("crewai.tools.mcp_tool_wrapper.MCP_TOOL_EXECUTION_TIMEOUT", 0.01),
        patch("crewai.tools.mcp_tool_wrapper.MCP_MAX_RETRIES", 2),
        patch(
            "crewai.tools.mcp_tool_wrapper.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep_mock,
        _patch_mcp_session(slow_then_ok_call_tool),
    ):
        result = await tool._run_async(query="test")

    assert result == "ok"
    assert attempts == 2
    sleep_mock.assert_awaited_once_with(1)
