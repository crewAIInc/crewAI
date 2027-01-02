import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from a2a.types import TaskState
from crewai.a2a.updates.streaming.handler import StreamingHandler


class _FakeAgentCard:
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        return {}


class _FakeClient:
    def __init__(self, calls: list[str], error: Exception | None = None) -> None:
        self.calls = calls
        self.error = error

    async def send_message(self, message: Any) -> Any:
        if self.error is not None:
            raise self.error
        # Keep the SSE stream open until the caller cancels the task.
        await asyncio.Event().wait()
        yield None

    async def get_task(self, params: Any) -> Any:
        self.calls.append("get_task")
        return SimpleNamespace(
            id="task-1",
            context_id=None,
            history=[],
            status=SimpleNamespace(state=TaskState.completed, message=None),
        )


def _execute(client: _FakeClient) -> Any:
    return StreamingHandler.execute(
        client=client,
        message=SimpleNamespace(),
        new_messages=[],
        agent_card=_FakeAgentCard(),
        task_id="task-1",
        endpoint="https://a2a.example.com",
    )


@pytest.mark.asyncio
async def test_cancelled_stream_does_not_trigger_recovery() -> None:
    calls: list[str] = []
    task = asyncio.create_task(_execute(_FakeClient(calls)))
    await asyncio.sleep(0.05)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert calls == []


@pytest.mark.asyncio
async def test_connection_error_still_triggers_recovery() -> None:
    calls: list[str] = []
    result = await _execute(_FakeClient(calls, ConnectionError("stream broke")))

    assert calls == ["get_task"]
    assert result is not None
    assert result.get("status") == TaskState.completed
