"""Cancelling an async conversion must stop the pending model request."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from crewai.utilities.converter import Converter
from pydantic import BaseModel


class Report(BaseModel):
    count: int


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "function_calling"),
    [("ato_pydantic", False), ("ato_pydantic", True), ("ato_json", False)],
)
async def test_cancellation_stops_conversion_without_retry(
    method: str, function_calling: bool
) -> None:
    started = asyncio.Event()
    interrupted = asyncio.Event()

    async def respond(*args: object, **kwargs: object) -> str:
        # A retry can complete, so swallowing cancellation fails the assertion
        # rather than leaving a second request blocked indefinitely.
        if started.is_set():
            return '{"count": 3}'
        started.set()
        try:
            await asyncio.Future()
        finally:
            interrupted.set()
        return '{"count": 3}'

    llm = Mock()
    llm.supports_function_calling.return_value = function_calling
    llm.acall = AsyncMock(side_effect=respond)
    converter = Converter(
        llm=llm,
        text="three items",
        model=Report,
        instructions="Return a report.",
        max_attempts=3,
    )
    task = asyncio.create_task(getattr(converter, method)())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert interrupted.is_set()
    assert llm.acall.await_count == 1
    llm.call.assert_not_called()
