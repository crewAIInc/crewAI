"""A refusal to a structured-output request is returned, not re-asked.

When the model refuses a ``response_format`` request, OpenAI returns
``message.parsed = None`` with the reason in ``message.refusal``. The provider
must hand that refusal back instead of sending the same messages again without
the schema.

These tests drive the real OpenAI SDK over ``httpx.MockTransport``.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import openai
import pytest
from pydantic import BaseModel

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
