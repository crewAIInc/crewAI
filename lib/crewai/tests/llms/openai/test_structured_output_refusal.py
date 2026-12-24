"""A refusal to a structured-output request is returned, not re-asked.

When the model refuses a ``response_format`` request, OpenAI returns
``message.parsed = None`` with the reason in ``message.refusal``. The provider
must hand that refusal back instead of sending the same messages again without
the schema.

These tests drive the real OpenAI SDK over ``httpx.MockTransport``.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from typing import Any

import httpx
import openai
import pytest
from pydantic import BaseModel

from crewai import LLM
from crewai.hooks import (
    HookAborted,
    LLMCallHookContext,
    register_after_llm_call_hook,
    unregister_after_llm_call_hook,
)
from crewai.llms.providers.openai.completion import OpenAICompletion


BASE_URL = "https://api.openai.com/v1"
REFUSAL = "I'm sorry, I can't help with that."


class Answer(BaseModel):
    """Minimal structured-output target."""

    a: str


def _refusal_body() -> dict[str, Any]:
    return {
        "id": "chatcmpl-refusal",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": None, "refusal": REFUSAL},
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
    }


def _make_llm(requests: list[dict[str, Any]]) -> OpenAICompletion:
    def responder(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=_refusal_body())

    llm = OpenAICompletion(model="gpt-4o", api_key="sk-test")
    transport = httpx.MockTransport(responder)
    llm._client = openai.OpenAI(
        api_key="sk-test", base_url=BASE_URL, http_client=httpx.Client(transport=transport)
    )
    llm._async_client = openai.AsyncOpenAI(
        api_key="sk-test",
        base_url=BASE_URL,
        http_client=httpx.AsyncClient(transport=transport),
    )
    return llm


def test_call_returns_refusal_without_second_request() -> None:
    requests: list[dict[str, Any]] = []
    llm = _make_llm(requests)

    result = llm.call("hi", response_model=Answer)

    assert result == REFUSAL
    assert len(requests) == 1
    assert "response_format" in requests[0]


@pytest.mark.asyncio
async def test_acall_returns_refusal_without_second_request() -> None:
    requests: list[dict[str, Any]] = []
    llm = _make_llm(requests)

    result = await llm.acall("hi", response_model=Answer)

    assert result == REFUSAL
    assert len(requests) == 1
    assert "response_format" in requests[0]



def test_call_refusal_counts_token_usage_once() -> None:
    requests: list[dict[str, Any]] = []
    llm = _make_llm(requests)
    expected = _refusal_body()["usage"]

    llm.call("hi", response_model=Answer)

    usage = llm.get_token_usage_summary()
    assert usage.successful_requests == 1
    assert usage.total_tokens == expected["total_tokens"]

# --- A refusal gets the same string post-processing as ordinary content ---
#
# These drive the public ``LLM`` factory and the public hook registration API.

STOP = "Observation:"
TEXT_WITH_STOP = f"I can't help with that.\n{STOP} more text"
TRUNCATED = "I can't help with that."  # _apply_stop_words strips


def _body(*, content: str | None, refusal: str | None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content, "refusal": refusal},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _llm_over(body: dict[str, Any], requests: list[dict[str, Any]], **kwargs: Any) -> Any:
    def responder(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    llm = LLM(model="openai/gpt-4o", api_key="x", **kwargs)
    assert isinstance(llm, OpenAICompletion)
    transport = httpx.MockTransport(responder)
    llm._client = openai.OpenAI(
        api_key="x", base_url=BASE_URL, http_client=httpx.Client(transport=transport)
    )
    llm._async_client = openai.AsyncOpenAI(
        api_key="x", base_url=BASE_URL, http_client=httpx.AsyncClient(transport=transport)
    )
    return llm


@pytest.fixture
def after_hook() -> Iterator[Any]:
    """Register one after-LLM-call hook through the public API; always unregister."""
    registered: list[Any] = []

    def register(fn: Any) -> None:
        register_after_llm_call_hook(fn)
        registered.append(fn)

    yield register
    for fn in registered:
        unregister_after_llm_call_hook(fn)


def _replace_hook(context: LLMCallHookContext) -> str:
    return f"[hooked] {context.response}"


def test_call_refusal_applies_stop_words() -> None:
    requests: list[dict[str, Any]] = []
    llm = _llm_over(_body(content=None, refusal=TEXT_WITH_STOP), requests, stop=[STOP])

    result = llm.call("hi", response_model=Answer)

    assert result == TRUNCATED
    assert len(requests) == 1
    assert "response_format" in requests[0]


def test_call_content_applies_stop_words_control() -> None:
    requests: list[dict[str, Any]] = []
    llm = _llm_over(_body(content=TEXT_WITH_STOP, refusal=None), requests, stop=[STOP])

    assert llm.call("hi") == TRUNCATED
    assert len(requests) == 1


def test_call_refusal_runs_after_llm_call_hook(after_hook: Any) -> None:
    after_hook(_replace_hook)
    requests: list[dict[str, Any]] = []
    llm = _llm_over(_body(content=None, refusal=REFUSAL), requests)

    result = llm.call("hi", response_model=Answer)

    assert result == f"[hooked] {REFUSAL}"
    assert len(requests) == 1
    assert "response_format" in requests[0]


def test_call_content_runs_after_llm_call_hook_control(after_hook: Any) -> None:
    after_hook(_replace_hook)
    requests: list[dict[str, Any]] = []
    llm = _llm_over(_body(content="plain answer", refusal=None), requests)

    assert llm.call("hi") == "[hooked] plain answer"
    assert len(requests) == 1


def test_call_refusal_hook_sees_truncated_text(after_hook: Any) -> None:
    """Stop words run before the hooks, as on the content path."""
    seen: list[str | None] = []

    def capture(context: LLMCallHookContext) -> None:
        seen.append(context.response)

    after_hook(capture)
    requests: list[dict[str, Any]] = []
    llm = _llm_over(_body(content=None, refusal=TEXT_WITH_STOP), requests, stop=[STOP])

    llm.call("hi", response_model=Answer)

    assert seen == [TRUNCATED]
    assert len(requests) == 1


def test_call_refusal_hook_can_abort(after_hook: Any) -> None:
    def abort(context: LLMCallHookContext) -> None:
        raise HookAborted("blocked refusal")

    after_hook(abort)
    requests: list[dict[str, Any]] = []
    llm = _llm_over(_body(content=None, refusal=REFUSAL), requests)

    with pytest.raises(HookAborted):
        llm.call("hi", response_model=Answer)
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_acall_refusal_applies_stop_words() -> None:
    requests: list[dict[str, Any]] = []
    llm = _llm_over(_body(content=None, refusal=TEXT_WITH_STOP), requests, stop=[STOP])

    result = await llm.acall("hi", response_model=Answer)

    assert result == TRUNCATED
    assert len(requests) == 1
    assert "response_format" in requests[0]


@pytest.mark.asyncio
async def test_acall_content_applies_stop_words_control() -> None:
    requests: list[dict[str, Any]] = []
    llm = _llm_over(_body(content=TEXT_WITH_STOP, refusal=None), requests, stop=[STOP])

    assert await llm.acall("hi") == TRUNCATED
    assert len(requests) == 1
