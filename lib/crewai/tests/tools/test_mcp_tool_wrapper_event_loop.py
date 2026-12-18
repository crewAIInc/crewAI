from contextvars import ContextVar
from unittest.mock import patch

import pytest

from crewai.tools.mcp_tool_wrapper import MCPToolWrapper


@pytest.fixture
def tool():
    return MCPToolWrapper({}, "echo", {}, "demo")


def test_run_without_event_loop(tool):
    with patch.object(MCPToolWrapper, "_run_async", return_value="ok") as call:
        assert tool.run() == "ok"
        call.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_run_in_event_loop_preserves_context(tool):
    request_id = ContextVar("request_id")
    request_id.set("abc")

    async def read_request_id():
        return request_id.get()

    with patch.object(
        MCPToolWrapper, "_run_async", side_effect=read_request_id
    ) as call:
        assert tool.run() == "abc"
        call.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_runtime_error_does_not_repeat_the_call(tool):
    with patch.object(
        MCPToolWrapper, "_run_async", side_effect=RuntimeError("offline")
    ) as call:
        assert tool.run() == "Error executing MCP tool echo: offline"
        call.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_arun_awaits_on_the_callers_loop(tool):
    with patch.object(MCPToolWrapper, "_run_async", return_value="ok") as call:
        assert await tool.arun() == "ok"
        call.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_arun_reports_errors_like_run(tool):
    with patch.object(
        MCPToolWrapper, "_run_async", side_effect=RuntimeError("offline")
    ):
        assert await tool.arun() == "Error executing MCP tool echo: offline"
