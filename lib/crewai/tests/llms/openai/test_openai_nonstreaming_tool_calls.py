"""Non-streaming chat tool-call execution with available_functions."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from openai.types.chat import ChatCompletion

from crewai.llms.providers.openai.completion import OpenAICompletion


def _completion_payload() -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "hallucinated_tool",
                                "arguments": "{}",
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            },
                        },
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _raw_response() -> SimpleNamespace:
    payload = _completion_payload()
    completion = ChatCompletion.model_validate(payload)
    return SimpleNamespace(
        text=json.dumps(payload), http_response=None, parse=lambda: completion
    )


def test_nonstreaming_skips_unknown_first_tool_call() -> None:
    executed: list[str] = []
    raw = _raw_response()
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=lambda **kw: raw)
            )
        )
    )
    llm = OpenAICompletion(model="gpt-4o", api_key="test-key")
    with patch.object(llm, "_get_sync_client", return_value=fake_client):
        result = llm.call(
            [{"role": "user", "content": "weather?"}],
            available_functions={
                "get_weather": lambda city: executed.append(city)
                or f"sunny in {city}"
            },
        )
    assert result == "sunny in Paris"
    assert executed == ["Paris"]


@pytest.mark.asyncio
async def test_async_nonstreaming_skips_unknown_first_tool_call() -> None:
    executed: list[str] = []
    raw = _raw_response()

    async def create(**kw):  # type: ignore[no-untyped-def]
        return raw

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=create)
            )
        )
    )
    llm = OpenAICompletion(model="gpt-4o", api_key="test-key")
    with patch.object(llm, "_get_async_client", return_value=fake_client):
        result = await llm.acall(
            [{"role": "user", "content": "weather?"}],
            available_functions={
                "get_weather": lambda city: executed.append(city)
                or f"sunny in {city}"
            },
        )
    assert result == "sunny in Paris"
    assert executed == ["Paris"]
