"""An execution timeout does not tell ToolUsage whether a write happened."""

import asyncio
from unittest.mock import MagicMock, patch

from crewai.tools.structured_tool import CrewStructuredTool
from crewai.tools.tool_calling import ToolCalling
from crewai.tools.tool_usage import ToolUsage
import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("attempts", [1, 3])
@pytest.mark.parametrize("with_args", [False, True], ids=["empty", "with_args"])
@pytest.mark.parametrize(
    "write_first", [False, True], ids=["before_write", "after_write"]
)
async def test_timeout_does_not_replay_tool(
    asynchronous: bool, attempts: int, with_args: bool, write_first: bool
) -> None:
    calls = 0
    writes: list[str] = []

    def record(value: str = "default") -> str:
        """Record a value, timing out only on the first attempt."""
        nonlocal calls
        calls += 1
        if write_first or calls > 1:
            writes.append(value)
        if calls == 1:
            raise TimeoutError("response lost")
        return "ok"

    async def arecord(value: str = "default") -> str:
        """Record a value asynchronously."""
        try:
            return record(value)
        except TimeoutError as exc:
            raise asyncio.TimeoutError(str(exc)) from exc

    tool = CrewStructuredTool.from_function(arecord if asynchronous else record)
    usage = ToolUsage(
        tools_handler=None, tools=[tool], task=None, function_calling_llm=None
    )
    usage._telemetry = MagicMock()
    usage._max_parsing_attempts = attempts
    calling = ToolCalling(
        tool_name=tool.name, arguments={"value": "explicit"} if with_args else {}
    )

    if asynchronous:
        result = await usage.ause(calling, tool.name)
    else:
        result = usage.use(calling, tool.name)

    assert calls == 1
    expected = "explicit" if with_args else "default"
    assert writes == ([expected] if write_first else [])
    assert "response lost" in result
    assert usage.last_failure is not None
    assert usage.last_failure.code == "TimeoutError"
    assert not usage.last_failure.retryable
    usage._telemetry.tool_usage_error.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_timeout_before_invocation_preserves_schema_fallback(
    asynchronous: bool,
) -> None:
    writes: list[str] = []

    def record(value: str) -> str:
        """Record a value."""
        writes.append(value)
        return "ok"

    tool = CrewStructuredTool.from_function(record)
    usage = ToolUsage(
        tools_handler=None, tools=[tool], task=None, function_calling_llm=None
    )
    usage._telemetry = MagicMock()
    calling = ToolCalling(tool_name=tool.name, arguments={"value": "once"})
    with patch.object(tool.args_schema, "model_json_schema", side_effect=TimeoutError):
        if asynchronous:
            result = await usage.ause(calling, tool.name)
        else:
            result = usage.use(calling, tool.name)

    assert result == "ok"
    assert writes == ["once"]
    assert usage.last_failure is None
