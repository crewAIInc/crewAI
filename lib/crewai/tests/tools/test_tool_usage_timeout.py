"""An execution timeout does not tell ToolUsage whether a write happened."""

import asyncio
from concurrent.futures import Future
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
    assert "outcome is unknown" in result
    assert "Verify the outcome before retrying" in result
    assert usage.last_failure is not None
    assert "response lost" in usage.last_failure.message
    assert "outcome is unknown" in usage.last_failure.message
    assert usage.last_failure.code == "TimeoutError"
    assert not usage.last_failure.retryable
    usage._telemetry.tool_usage_error.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("late", [False, True], ids=["partial_write", "late_write"])
async def test_timeout_does_not_duplicate_batch_writes(
    asynchronous: bool, late: bool
) -> None:
    writes: list[str] = []
    pending: Future[None] = Future()
    items = ["A", "B", "C"]

    def write_batch(batch: list[str]) -> str:
        """Simulate a service that can still commit after the caller times out."""
        if late:
            pending.add_done_callback(lambda _: writes.extend(batch))
        else:
            writes.extend(batch[:2])
        raise TimeoutError()

    tool = CrewStructuredTool.from_function(write_batch)
    usage = ToolUsage(
        tools_handler=None, tools=[tool], task=None, function_calling_llm=None
    )
    usage._telemetry = MagicMock()
    calling = ToolCalling(tool_name=tool.name, arguments={"batch": items})

    if asynchronous:
        result = await usage.ause(calling, tool.name)
    else:
        result = usage.use(calling, tool.name)

    assert writes == ([] if late else ["A", "B"])
    # Release every queued write only after ToolUsage has returned.
    pending.set_result(None)
    assert writes == (items if late else ["A", "B"])
    assert "may have succeeded" in result
    assert "Verify the outcome before retrying" in result
    assert usage.last_failure is not None
    assert not usage.last_failure.retryable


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
