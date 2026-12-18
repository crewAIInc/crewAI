"""Tool calls in streamed Chat Completions with a ``response_model``.

A tool-call turn carries no structured output, so the structured stream must
hand the calls on like the unstructured stream does instead of dropping them.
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


class Weather(BaseModel):
    forecast: str


def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _tool_call_stream() -> bytes:
    """A get_weather call whose arguments arrive in pieces."""
    chunks = [
        _chunk(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": ""},
                    }
                ],
            }
        ),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}),
        _chunk({}, finish_reason="tool_calls"),
    ]
    payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (payload + "data: [DONE]\n\n").encode()


def _make_llm() -> OpenAICompletion:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_tool_call_stream(),
            headers={"content-type": "text/event-stream"},
        )

    llm = OpenAICompletion(model="gpt-4o", api_key="sk-test", stream=True)
    transport = httpx.MockTransport(respond)
    llm._client = openai.OpenAI(
        api_key="sk-test", base_url=BASE_URL, http_client=httpx.Client(transport=transport)
    )
    llm._async_client = openai.AsyncOpenAI(
        api_key="sk-test",
        base_url=BASE_URL,
        http_client=httpx.AsyncClient(transport=transport),
    )
    return llm


async def _call(llm: OpenAICompletion, use_async: bool, **kwargs: Any) -> Any:
    if use_async:
        return await llm.acall("Weather in Paris?", response_model=Weather, **kwargs)
    return llm.call("Weather in Paris?", response_model=Weather, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_structured_stream_executes_registered_tool(use_async: bool) -> None:
    calls: list[dict[str, Any]] = []

    def get_weather(city: str) -> str:
        calls.append({"city": city})
        return f"Sunny in {city}"

    result = await _call(
        _make_llm(), use_async, available_functions={"get_weather": get_weather}
    )

    assert calls == [{"city": "Paris"}]
    assert result == "Sunny in Paris"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_structured_stream_returns_tool_calls_without_functions(
    use_async: bool,
) -> None:
    result = await _call(_make_llm(), use_async)

    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["id"] == "call_1"
    assert result[0]["function"]["name"] == "get_weather"
    assert json.loads(result[0]["function"]["arguments"]) == {"city": "Paris"}
