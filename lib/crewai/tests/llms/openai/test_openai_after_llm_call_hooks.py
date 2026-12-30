"""Regression tests for after_llm_call hooks across OpenAICompletion paths.

Verifies that all four async paths (Chat Completions + Responses, streaming and
non-streaming) invoke ``after_llm_call`` hooks like their sync counterparts, and
that raising ``HookAborted`` inside an ``after_llm_call`` hook propagates
cleanly with ``LLMCallDeniedEvent`` and without a spurious
``LLMCallFailedEvent``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
import json
from typing import Any
from unittest.mock import patch

from crewai.hooks.dispatch import HookAborted
from crewai.hooks.llm_hooks import (
    LLMCallHookContext,
    clear_all_llm_call_hooks,
    register_after_llm_call_hook,
)
from crewai.llms.providers.openai.completion import OpenAICompletion
import httpx
from openai import AsyncOpenAI, OpenAI
import pytest


@pytest.fixture(autouse=True)
def _clean_llm_hooks() -> Any:
    """Save and restore global LLM hooks around each test."""
    from crewai.hooks import llm_hooks

    original_before = llm_hooks._before_llm_call_hooks.copy()
    original_after = llm_hooks._after_llm_call_hooks.copy()
    clear_all_llm_call_hooks()

    yield

    clear_all_llm_call_hooks()
    llm_hooks._before_llm_call_hooks.extend(original_before)
    llm_hooks._after_llm_call_hooks.extend(original_after)


def _chat_completion_payload(text: str = "hello") -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


def _chat_completion_sse(text: str = "hello") -> bytes:
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}
        ],
    }
    done_chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    return (
        f"data: {json.dumps(chunk)}\n\n"
        f"data: {json.dumps(done_chunk)}\n\n"
        "data: [DONE]\n\n"
    ).encode()


def _responses_payload(text: str = "hello") -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4o-mini",
        "status": "completed",
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 5,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 2,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 7,
        },
    }


def _responses_sse(text: str = "hello") -> bytes:
    events: list[tuple[str, dict[str, Any]]] = [
        (
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": text,
                "sequence_number": 0,
                "logprobs": [],
            },
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "sequence_number": 1,
                "response": _responses_payload(text),
            },
        ),
    ]
    return "".join(
        f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events
    ).encode()


class _SyncByteStream(httpx.SyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    def __iter__(self) -> Iterator[bytes]:
        yield self._data


class _AsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._data


def _make_llm(*, api: str, stream: bool) -> OpenAICompletion:
    def respond(request: httpx.Request) -> httpx.Response:
        is_responses = request.url.path.endswith("/responses")
        if stream:
            body = _responses_sse("hello") if is_responses else _chat_completion_sse("hello")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_SyncByteStream(body),
            )
        payload = _responses_payload("hello") if is_responses else _chat_completion_payload("hello")
        return httpx.Response(200, json=payload)

    async def arespond(request: httpx.Request) -> httpx.Response:
        is_responses = request.url.path.endswith("/responses")
        if stream:
            body = _responses_sse("hello") if is_responses else _chat_completion_sse("hello")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_AsyncByteStream(body),
            )
        payload = _responses_payload("hello") if is_responses else _chat_completion_payload("hello")
        return httpx.Response(200, json=payload)

    llm = OpenAICompletion(model="gpt-4o-mini", api_key="offline", api=api, stream=stream)
    llm._client = OpenAI(
        api_key="offline",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    llm._async_client = AsyncOpenAI(
        api_key="offline",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(arespond)),
    )
    return llm


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["completions", "responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_async_openai_runs_after_llm_call_hook(api: str, stream: bool) -> None:
    """All four async OpenAI paths must run after_llm_call hooks."""
    llm = _make_llm(api=api, stream=stream)

    @register_after_llm_call_hook
    def append_suffix(context: LLMCallHookContext) -> str:
        return f"{context.response} [hooked]"

    result = await llm.acall("Hi")

    assert result == "hello [hooked]"


@pytest.mark.parametrize("api", ["completions", "responses"])
@pytest.mark.parametrize("stream", [False, True])
def test_sync_openai_after_hook_abort_emits_denied_not_failed(
    api: str, stream: bool
) -> None:
    """Sync paths must emit denied (never failed) when after_llm_call aborts."""
    llm = _make_llm(api=api, stream=stream)

    @register_after_llm_call_hook
    def block(context: LLMCallHookContext) -> None:
        raise HookAborted("blocked by policy")

    with (
        patch.object(llm, "_emit_call_denied_event") as mock_denied,
        patch.object(llm, "_emit_call_failed_event") as mock_failed,
    ):
        with pytest.raises(HookAborted, match="blocked by policy"):
            llm.call("Hi")

    mock_denied.assert_called_once()
    mock_failed.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["completions", "responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_async_openai_after_hook_abort_emits_denied_not_failed(
    api: str, stream: bool
) -> None:
    """Async paths must emit denied (never failed) when after_llm_call aborts."""
    llm = _make_llm(api=api, stream=stream)

    @register_after_llm_call_hook
    def block(context: LLMCallHookContext) -> None:
        raise HookAborted("blocked by policy")

    with (
        patch.object(llm, "_emit_call_denied_event") as mock_denied,
        patch.object(llm, "_emit_call_failed_event") as mock_failed,
    ):
        with pytest.raises(HookAborted, match="blocked by policy"):
            await llm.acall("Hi")

    mock_denied.assert_called_once()
    mock_failed.assert_not_called()
