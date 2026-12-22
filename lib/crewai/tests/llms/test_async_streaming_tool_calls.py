"""Regression tests for async streaming tool-call argument accumulation in LLM."""

from unittest.mock import patch

from crewai.llm import LLM
import pytest


pytest.importorskip("litellm")


@pytest.mark.asyncio
async def test_async_streaming_tool_call_executes_without_doubling_arguments() -> None:
    """_ahandle_streaming_response must not pass already-accumulated args to
    _handle_streaming_tool_calls, which appends tool_call.function.arguments
    and would otherwise double the JSON payload and fail json.loads.
    """
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )

    chunks = [
        ModelResponseStream(
            id="chatcmpl-stream-1",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        role="assistant",
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                index=0,
                                id="call_1",
                                type="function",
                                function=Function(
                                    name="get_weather",
                                    arguments='{"location":',
                                ),
                            )
                        ],
                    ),
                )
            ],
        ),
        ModelResponseStream(
            id="chatcmpl-stream-1",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                index=0,
                                function=Function(
                                    name=None,
                                    arguments=' "Paris"}',
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
        ),
    ]

    async def _stream():
        for chunk in chunks:
            yield chunk

    async def _acompletion(*args, **kwargs):
        return _stream()

    called_with: list[str] = []

    def get_weather(location: str) -> str:
        called_with.append(location)
        return f"Sunny in {location}"

    llm = LLM(model="openai/gpt-4o-mini", is_litellm=True, stream=True)
    with patch("crewai.llm.litellm.acompletion", side_effect=_acompletion):
        result = await llm.acall(
            "What is the weather in Paris?",
            available_functions={"get_weather": get_weather},
        )

    assert called_with == ["Paris"]
    assert result == "Sunny in Paris"


@pytest.mark.asyncio
async def test_async_streaming_tool_call_single_chunk_arguments() -> None:
    """Single-chunk async streaming tool calls must also execute cleanly."""
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )

    chunk = ModelResponseStream(
        id="chatcmpl-stream-2",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            index=0,
                            id="call_2",
                            type="function",
                            function=Function(
                                name="lookup_city",
                                arguments='{"city": "Tokyo"}',
                            ),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
    )

    async def _stream():
        yield chunk

    async def _acompletion(*args, **kwargs):
        return _stream()

    llm = LLM(model="openai/gpt-4o-mini", is_litellm=True, stream=True)
    with patch("crewai.llm.litellm.acompletion", side_effect=_acompletion):
        result = await llm.acall(
            "Lookup Tokyo",
            available_functions={"lookup_city": lambda city: f"Found {city}"},
        )

    assert result == "Found Tokyo"
