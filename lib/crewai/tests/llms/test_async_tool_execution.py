"""Regression tests for async tool execution across native LLM providers.

``BaseLLM._ahandle_tool_execution`` awaits awaitable tool results so coroutine
functions run to completion instead of being stringified into
``"<coroutine object ...>"`` and leaking unawaited coroutines.

These offline tests verify that every native provider's ``acall()`` path
(non-streaming and streaming, plus Anthropic's ``_ahandle_tool_use_conversation``)
delegates to ``_ahandle_tool_execution`` for both async and sync tools without
requiring network access or real API keys.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterable
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from crewai.llms.providers.openai.completion import OpenAICompletion


try:
    from anthropic.types import Message as AnthropicMessage
    from crewai.llms.providers.anthropic.completion import AnthropicCompletion

    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

try:
    from azure.ai.inference.models import (
        ChatCompletions,
        StreamingChatCompletionsUpdate,
    )
    from crewai.llms.providers.azure.completion import AzureCompletion

    HAS_AZURE = True
except ImportError:
    HAS_AZURE = False

try:
    from crewai.llms.providers.bedrock.completion import BedrockCompletion

    HAS_BEDROCK = True
except ImportError:
    HAS_BEDROCK = False

try:
    from google.genai import types as genai_types
    from google.genai.models import AsyncModels as GenAIAsyncModels

    from crewai.llms.providers.gemini.completion import GeminiCompletion

    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


WEATHER_TOOL_OPENAI: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


class _AsyncIterStream:
    """Minimal async iterator wrapping a finite sequence of streamed chunks."""

    def __init__(self, items: Iterable[Any]) -> None:
        self._items = list(items)

    def __aiter__(self) -> AsyncIterator[Any]:
        self._iter = iter(self._items)
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


# ---------------------------------------------------------------------------
# OpenAI Chat Completions (non-streaming & streaming)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_acall_non_streaming_awaits_async_tool() -> None:
    """OpenAI Chat Completions non-streaming acall() awaits coroutine tools."""
    called_with: list[str] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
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
                                        "name": "get_weather",
                                        "arguments": '{"city": "Tokyo"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    llm = OpenAICompletion(model="gpt-4o-mini", api_key="test-key")
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm._async_client = llm._get_async_client().with_options(http_client=async_http)

    try:
        result = await llm.acall(
            [{"role": "user", "content": "Weather in Tokyo?"}],
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )
    finally:
        await async_http.aclose()

    assert called_with == ["Tokyo"]
    assert result == "Sunny in Tokyo"


@pytest.mark.asyncio
async def test_openai_acall_non_streaming_supports_sync_tool() -> None:
    """OpenAI Chat Completions acall() keeps synchronous tools working."""

    def get_weather(city: str) -> str:
        return f"Cloudy in {city}"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-sync",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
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
                                        "name": "get_weather",
                                        "arguments": '{"city": "Paris"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    llm = OpenAICompletion(model="gpt-4o-mini", api_key="test-key")
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm._async_client = llm._get_async_client().with_options(http_client=async_http)

    try:
        result = await llm.acall(
            [{"role": "user", "content": "Weather in Paris?"}],
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )
    finally:
        await async_http.aclose()

    assert result == "Cloudy in Paris"


@pytest.mark.asyncio
async def test_openai_acall_streaming_awaits_async_tool() -> None:
    """OpenAI Chat Completions streaming acall() awaits coroutine tools."""
    called_with: list[str] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    chunk_1 = {
        "id": "chatcmpl-stream-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_stream_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":'},
                        }
                    ],
                },
                "finish_reason": None,
            }
        ],
    }
    chunk_2 = {
        "id": "chatcmpl-stream-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": ' "Tokyo"}'},
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    sse_body = (
        f"data: {json.dumps(chunk_1)}\n\n"
        f"data: {json.dumps(chunk_2)}\n\n"
        "data: [DONE]\n\n"
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    llm = OpenAICompletion(model="gpt-4o-mini", api_key="test-key", stream=True)
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm._async_client = llm._get_async_client().with_options(http_client=async_http)

    try:
        result = await llm.acall(
            [{"role": "user", "content": "Weather in Tokyo?"}],
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )
    finally:
        await async_http.aclose()

    assert called_with == ["Tokyo"]
    assert result == "Sunny in Tokyo"


# ---------------------------------------------------------------------------
# Anthropic (non-streaming, streaming & _ahandle_tool_use_conversation)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ANTHROPIC, reason="anthropic extra not installed")
@pytest.mark.asyncio
async def test_anthropic_acall_non_streaming_awaits_async_tool() -> None:
    """Anthropic non-streaming acall() awaits coroutine tools."""
    called_with: list[str] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-20241022",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_weather",
                        "input": {"city": "Tokyo"},
                    }
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    llm = AnthropicCompletion(model="claude-3-5-sonnet-20241022", api_key="test-key")
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm._async_client = llm._get_async_client().with_options(http_client=async_http)

    try:
        result = await llm.acall(
            [{"role": "user", "content": "Weather in Tokyo?"}],
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )
    finally:
        await async_http.aclose()

    assert called_with == ["Tokyo"]
    assert result == "Sunny in Tokyo"


@pytest.mark.skipif(not HAS_ANTHROPIC, reason="anthropic extra not installed")
@pytest.mark.asyncio
async def test_anthropic_acall_streaming_awaits_async_tool() -> None:
    """Anthropic streaming acall() awaits coroutine tools."""
    called_with: list[str] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_stream_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": "claude-3-5-sonnet-20241022",
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_stream_1",
                    "name": "get_weather",
                    "input": {},
                },
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"city": "Tokyo"}',
                },
            },
        ),
        (
            "content_block_stop",
            {"type": "content_block_stop", "index": 0},
        ),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    sse_body = "".join(
        f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"
        for event_name, payload in events
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    llm = AnthropicCompletion(
        model="claude-3-5-sonnet-20241022", api_key="test-key", stream=True
    )
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm._async_client = llm._get_async_client().with_options(http_client=async_http)

    try:
        result = await llm.acall(
            [{"role": "user", "content": "Weather in Tokyo?"}],
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )
    finally:
        await async_http.aclose()

    assert called_with == ["Tokyo"]
    assert result == "Sunny in Tokyo"


@pytest.mark.skipif(not HAS_ANTHROPIC, reason="anthropic extra not installed")
@pytest.mark.asyncio
async def test_anthropic_ahandle_tool_use_conversation_awaits_async_tool() -> None:
    """Anthropic _ahandle_tool_use_conversation sends awaited tool output."""
    called_with: list[str] = []
    sent_payloads: list[dict[str, Any]] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "msg_followup",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-20241022",
                "content": [{"type": "text", "text": "It is sunny in Tokyo."}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 20, "output_tokens": 8},
            },
        )

    initial_response = AnthropicMessage.model_validate(
        {
            "id": "msg_initial",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-sonnet-20241022",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_conv_1",
                    "name": "get_weather",
                    "input": {"city": "Tokyo"},
                }
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    )

    llm = AnthropicCompletion(model="claude-3-5-sonnet-20241022", api_key="test-key")
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm._async_client = llm._get_async_client().with_options(http_client=async_http)

    try:
        result = await llm._ahandle_tool_use_conversation(
            initial_response=initial_response,
            tool_uses=[initial_response.content[0]],  # type: ignore[list-item]
            params={
                "model": "claude-3-5-sonnet-20241022",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            },
            available_functions={"get_weather": get_weather},
        )
    finally:
        await async_http.aclose()

    assert called_with == ["Tokyo"]
    assert result == "It is sunny in Tokyo."
    assert len(sent_payloads) == 1
    tool_result_msg = sent_payloads[0]["messages"][-1]
    assert tool_result_msg["content"][0]["content"] == "Sunny in Tokyo"


# ---------------------------------------------------------------------------
# Azure AI Inference (non-streaming & streaming)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_AZURE, reason="azure-ai-inference extra not installed")
@pytest.mark.asyncio
async def test_azure_acall_non_streaming_awaits_async_tool() -> None:
    """Azure non-streaming acall() awaits coroutine tools."""
    called_with: list[str] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    response = ChatCompletions(
        {
            "id": "chatcmpl-azure-1",
            "created": 1700000000,
            "model": "gpt-4o",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_azure_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "Tokyo"}',
                                },
                            }
                        ],
                    },
                }
            ],
        }
    )

    llm = AzureCompletion(
        model="gpt-4o",
        api_key="test-key",
        endpoint="https://test.openai.azure.com",
    )
    mock_async_client = MagicMock()
    mock_async_client.complete = AsyncMock(return_value=response)

    with patch.object(llm, "_get_async_client", return_value=mock_async_client):
        result = await llm.acall(
            [{"role": "user", "content": "Weather in Tokyo?"}],
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )

    assert called_with == ["Tokyo"]
    assert result == "Sunny in Tokyo"


@pytest.mark.skipif(not HAS_AZURE, reason="azure-ai-inference extra not installed")
@pytest.mark.asyncio
async def test_azure_acall_streaming_awaits_async_tool() -> None:
    """Azure streaming acall() awaits coroutine tools."""
    called_with: list[str] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    chunks = [
        StreamingChatCompletionsUpdate(
            {
                "id": "chatcmpl-azure-stream-1",
                "model": "gpt-4o",
                "created": None,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_azure_stream_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city":',
                                    },
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            }
        ),
        StreamingChatCompletionsUpdate(
            {
                "id": "chatcmpl-azure-stream-1",
                "model": "gpt-4o",
                "created": None,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_azure_stream_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": ' "Tokyo"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        ),
    ]

    llm = AzureCompletion(
        model="gpt-4o",
        api_key="test-key",
        endpoint="https://test.openai.azure.com",
        stream=True,
    )
    mock_async_client = MagicMock()
    mock_async_client.complete = AsyncMock(return_value=_AsyncIterStream(chunks))

    with patch.object(llm, "_get_async_client", return_value=mock_async_client):
        result = await llm.acall(
            [{"role": "user", "content": "Weather in Tokyo?"}],
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )

    assert called_with == ["Tokyo"]
    assert result == "Sunny in Tokyo"


# ---------------------------------------------------------------------------
# Bedrock Converse (non-streaming & streaming)
# ---------------------------------------------------------------------------


def _build_bedrock_llm(*, stream: bool = False) -> Any:
    with (
        patch.dict(
            os.environ,
            {
                "AWS_ACCESS_KEY_ID": "test-access-key",
                "AWS_SECRET_ACCESS_KEY": "test-secret-key",
                "AWS_DEFAULT_REGION": "us-east-1",
            },
        ),
        patch("crewai.llms.providers.bedrock.completion.Session"),
    ):
        return BedrockCompletion(
            model="anthropic.claude-3-5-sonnet-20241022-v2:0",
            stream=stream,
        )


@pytest.mark.skipif(not HAS_BEDROCK, reason="bedrock extra not installed")
@pytest.mark.asyncio
async def test_bedrock_acall_non_streaming_awaits_async_tool() -> None:
    """Bedrock non-streaming acall() awaits coroutine tools before follow-up."""
    called_with: list[str] = []
    converse_calls: list[dict[str, Any]] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    responses = iter(
        [
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "toolUse": {
                                    "toolUseId": "tool-1",
                                    "name": "get_weather",
                                    "input": {"city": "Paris"},
                                }
                            }
                        ],
                    }
                },
                "stopReason": "tool_use",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
            },
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [{"text": "It is sunny in Paris."}],
                    }
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 20, "outputTokens": 6, "totalTokens": 26},
            },
        ]
    )

    async def fake_converse(**kwargs: Any) -> dict[str, Any]:
        converse_calls.append(kwargs)
        return next(responses)

    mock_async_client = MagicMock()
    mock_async_client.converse = fake_converse

    llm = _build_bedrock_llm(stream=False)
    with patch.object(
        llm, "_ensure_async_client", new=AsyncMock(return_value=mock_async_client)
    ):
        result = await llm.acall(
            [{"role": "user", "content": "Weather in Paris?"}],
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )

    assert called_with == ["Paris"]
    assert result == "It is sunny in Paris."
    assert len(converse_calls) == 2
    tool_result_msg = converse_calls[1]["messages"][-1]
    assert (
        tool_result_msg["content"][0]["toolResult"]["content"][0]["text"]
        == "Sunny in Paris"
    )


@pytest.mark.skipif(not HAS_BEDROCK, reason="bedrock extra not installed")
@pytest.mark.asyncio
async def test_bedrock_acall_streaming_awaits_async_tool() -> None:
    """Bedrock streaming acall() awaits coroutine tools before follow-up."""
    called_with: list[str] = []
    followup_calls: list[dict[str, Any]] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    stream_events = [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockStart": {
                "start": {"toolUse": {"toolUseId": "tool-stream-1", "name": "get_weather"}},
                "contentBlockIndex": 0,
            }
        },
        {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"city":'}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": ' "Paris"}'}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]

    async def fake_converse_stream(**_kwargs: Any) -> dict[str, Any]:
        return {"stream": _AsyncIterStream(stream_events)}

    async def fake_converse(**kwargs: Any) -> dict[str, Any]:
        followup_calls.append(kwargs)
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "It is sunny in Paris."}],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 20, "outputTokens": 6, "totalTokens": 26},
        }

    mock_async_client = MagicMock()
    mock_async_client.converse_stream = fake_converse_stream
    mock_async_client.converse = fake_converse

    llm = _build_bedrock_llm(stream=True)
    with patch.object(
        llm, "_ensure_async_client", new=AsyncMock(return_value=mock_async_client)
    ):
        result = await llm.acall(
            [{"role": "user", "content": "Weather in Paris?"}],
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )

    assert called_with == ["Paris"]
    assert result == "It is sunny in Paris."
    assert len(followup_calls) == 1
    tool_result_msg = followup_calls[0]["messages"][-1]
    assert (
        tool_result_msg["content"][0]["toolResult"]["content"][0]["text"]
        == "Sunny in Paris"
    )


# ---------------------------------------------------------------------------
# Gemini (non-streaming & streaming)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_GEMINI, reason="google-genai extra not installed")
@pytest.mark.asyncio
async def test_gemini_acall_non_streaming_awaits_async_tool() -> None:
    """Gemini non-streaming acall() awaits coroutine tools."""
    called_with: list[str] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    response = genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part.from_function_call(
                            name="get_weather", args={"city": "Tokyo"}
                        )
                    ],
                ),
                finish_reason=genai_types.FinishReason.STOP,
            )
        ]
    )

    llm = GeminiCompletion(model="gemini-2.5-flash", api_key="test-key")
    with patch.object(
        GenAIAsyncModels, "generate_content", new=AsyncMock(return_value=response)
    ):
        result = await llm.acall(
            "Weather in Tokyo?",
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )

    assert called_with == ["Tokyo"]
    assert result == "Sunny in Tokyo"


@pytest.mark.skipif(not HAS_GEMINI, reason="google-genai extra not installed")
@pytest.mark.asyncio
async def test_gemini_acall_streaming_awaits_async_tool() -> None:
    """Gemini streaming acall() awaits coroutine tools."""
    called_with: list[str] = []

    async def get_weather(city: str) -> str:
        called_with.append(city)
        return f"Sunny in {city}"

    chunk = genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part.from_function_call(
                            name="get_weather", args={"city": "Tokyo"}
                        )
                    ],
                ),
                finish_reason=genai_types.FinishReason.STOP,
            )
        ]
    )

    llm = GeminiCompletion(model="gemini-2.5-flash", api_key="test-key", stream=True)
    with patch.object(
        GenAIAsyncModels,
        "generate_content_stream",
        new=AsyncMock(return_value=_AsyncIterStream([chunk])),
    ):
        result = await llm.acall(
            "Weather in Tokyo?",
            tools=WEATHER_TOOL_OPENAI,
            available_functions={"get_weather": get_weather},
        )

    assert called_with == ["Tokyo"]
    assert result == "Sunny in Tokyo"
