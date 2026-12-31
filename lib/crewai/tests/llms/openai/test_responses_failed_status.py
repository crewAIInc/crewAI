"""Non-streaming Responses calls whose response reports ``status="failed"``.

Responses are built from OpenAI SDK models and served by fake clients, so no
network access or API key is needed.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.llm_events import LLMCallCompletedEvent, LLMCallFailedEvent
from crewai.llms.providers.openai.completion import OpenAICompletion
from openai.types.responses import Response
import pytest

from tests.utils import wait_for_event_handlers


MESSAGES = [{"role": "user", "content": "Say hello"}]


def _response(
    response_id: str, status: str, *, empty: bool = False, **extra: Any
) -> Response:
    output = (
        [
            {
                "id": f"msg_{response_id}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        ]
        if status == "completed" and not empty
        else []
    )
    return Response.model_validate(
        {
            "id": response_id,
            "created_at": 0,
            "object": "response",
            "model": "gpt-5.5",
            "output": output,
            "status": status,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            **extra,
        }
    )


def _failed(response_id: str = "resp_failed") -> Response:
    return _response(
        response_id,
        "failed",
        error={"code": "server_error", "message": "model overloaded"},
    )


def _llm(responses: list[Response], *, auto_chain: bool = False) -> OpenAICompletion:
    llm = OpenAICompletion(
        model="gpt-5.5",
        api="responses",
        api_key="sk-test",
        stream=False,
        auto_chain=auto_chain,
    )
    queue = list(responses)
    sent: list[dict[str, Any]] = []

    def create(**params: Any) -> Response:
        sent.append(params)
        return queue.pop(0)

    async def acreate(**params: Any) -> Response:
        return create(**params)

    llm._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    llm._async_client = SimpleNamespace(responses=SimpleNamespace(create=acreate))
    llm.sent = sent  # type: ignore[attr-defined]
    return llm


async def _call(llm: OpenAICompletion, mode: str) -> Any:
    if mode == "sync":
        return llm.call(MESSAGES)
    return await llm.acall(MESSAGES)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_failed_response_raises_with_the_provider_message(mode: str) -> None:
    llm = _llm([_failed()])

    with crewai_event_bus.scoped_handlers():
        completed: list[Any] = []
        failed: list[Any] = []
        crewai_event_bus.on(LLMCallCompletedEvent)(lambda _s, e: completed.append(e))
        crewai_event_bus.on(LLMCallFailedEvent)(lambda _s, e: failed.append(e))

        with pytest.raises(RuntimeError, match="model overloaded"):
            await _call(llm, mode)
        wait_for_event_handlers()

    # Same events as an HTTP 500 from the API: no completion, and failures
    # carrying the provider's message.
    assert completed == []
    assert failed and all("model overloaded" in event.error for event in failed)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_failed_response_does_not_move_the_chain(mode: str) -> None:
    llm = _llm(
        [_response("resp_1", "completed"), _failed("resp_2"), _response("resp_3", "completed")],
        auto_chain=True,
    )

    await _call(llm, mode)
    with pytest.raises(RuntimeError):
        await _call(llm, mode)
    assert llm.last_response_id == "resp_1"

    await _call(llm, mode)
    assert llm.sent[2]["previous_response_id"] == "resp_1"  # type: ignore[attr-defined]
    assert llm.last_response_id == "resp_3"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_completed_empty_response_still_returns_empty_text(mode: str) -> None:
    llm = _llm([_response("resp_1", "completed", empty=True)])

    assert await _call(llm, mode) == ""
