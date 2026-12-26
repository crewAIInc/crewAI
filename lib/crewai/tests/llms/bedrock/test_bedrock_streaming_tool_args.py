"""Regression tests for streaming Bedrock tool-call argument handling.

The streaming Converse handlers deliver tool input as a sequence of JSON
string deltas (``contentBlockDelta`` -> ``toolUse.input``) that are
accumulated separately from the tool-use block. These tests assert that the
accumulated input is folded back into the tool call at ``contentBlockStop``,
so executed tools receive their real arguments instead of an empty ``{}``.

This is the streaming counterpart of the non-streaming fix in #5415
(issue #4972).
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import BaseModel
import pytest

from crewai import Agent, LLM
from crewai.llms.providers.bedrock.completion import BedrockCompletion


def _make_tool_use_stream() -> list[dict]:
    """Synthetic Converse stream: a single tool call with JSON-chunked input."""
    # Tool input is delivered as two partial JSON string fragments that only
    # form valid JSON once concatenated: '{"city":' + ' "Paris"}'.
    chunk1 = '{"city":'
    chunk2 = ' "Paris"}'
    return [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockStart": {
                "start": {"toolUse": {"toolUseId": "tool-1", "name": "get_weather"}},
                "contentBlockIndex": 0,
            }
        },
        {"contentBlockDelta": {"delta": {"toolUse": {"input": chunk1}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": chunk2}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]


def _make_non_dict_tool_use_stream() -> list[dict]:
    """Synthetic Converse stream whose tool input is valid JSON but not an object.

    ``json.loads`` succeeds here (returns a string), so the parsed value must
    still be coerced to a dict before it reaches ``fn(**function_args)``.
    """
    return [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockStart": {
                "start": {"toolUse": {"toolUseId": "tool-1", "name": "get_weather"}},
                "contentBlockIndex": 0,
            }
        },
        {"contentBlockDelta": {"delta": {"toolUse": {"input": '"oops"'}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]


def _build_completion() -> BedrockCompletion:
    """Build a BedrockCompletion with mocked AWS credentials/session."""
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "test-access-key",
            "AWS_SECRET_ACCESS_KEY": "test-secret-key",
            "AWS_DEFAULT_REGION": "us-east-1",
        },
    ):
        with patch("crewai.llms.providers.bedrock.completion.Session"):
            llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
    assert isinstance(llm, BedrockCompletion)
    return llm


def test_streaming_tool_call_preserves_arguments():
    """Sync streaming: function_args must carry the streamed tool input."""
    llm = _build_completion()

    captured: dict = {}

    def capture(function_args, **kwargs):
        captured["args"] = function_args
        return None  # returning None stops the recursive _handle_converse call

    mock_client = MagicMock()
    mock_client.converse_stream.return_value = {"stream": _make_tool_use_stream()}

    with (
        patch.object(llm, "_get_sync_client", return_value=mock_client),
        patch.object(llm, "_handle_tool_execution", side_effect=capture),
    ):
        llm._handle_streaming_converse(
            messages=[{"role": "user", "content": "weather in Paris?"}],
            body={},
            available_functions={"get_weather": lambda **kw: "sunny"},
        )

    assert captured["args"] == {"city": "Paris"}


@pytest.mark.asyncio
async def test_async_streaming_tool_call_preserves_arguments():
    """Async streaming: function_args must carry the streamed tool input."""
    llm = _build_completion()

    class _AsyncStream:
        def __init__(self, events):
            self._events = events

        def __aiter__(self):
            self._it = iter(self._events)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration:
                raise StopAsyncIteration

    async def _converse_stream(**kwargs):
        return {"stream": _AsyncStream(_make_tool_use_stream())}

    mock_async_client = MagicMock()
    mock_async_client.converse_stream = _converse_stream

    async def _ensure(*args, **kwargs):
        return mock_async_client

    captured: dict = {}

    def capture(function_args, **kwargs):
        captured["args"] = function_args
        return None

    with (
        patch.object(llm, "_ensure_async_client", side_effect=_ensure),
        patch.object(llm, "_handle_tool_execution", side_effect=capture),
    ):
        await llm._ahandle_streaming_converse(
            messages=[{"role": "user", "content": "weather in Paris?"}],
            body={},
            available_functions={"get_weather": lambda **kw: "sunny"},
        )

    assert captured["args"] == {"city": "Paris"}


def test_streaming_non_dict_tool_input_raises_error():
    """Valid-but-non-object JSON input must raise ValueError without calling the tool."""
    llm = _build_completion()

    mock_client = MagicMock()
    mock_client.converse_stream.return_value = {
        "stream": _make_non_dict_tool_use_stream()
    }

    with (
        patch.object(llm, "_get_sync_client", return_value=mock_client),
        patch.object(llm, "_handle_tool_execution") as mock_execute,
    ):
        with pytest.raises(ValueError, match="expected JSON object"):
            llm._handle_streaming_converse(
                messages=[{"role": "user", "content": "weather in Paris?"}],
                body={},
                available_functions={"get_weather": lambda city="London": city},
            )

    mock_execute.assert_not_called()


class _AsyncStream:
    def __init__(self, events):
        self._events = events

    def __aiter__(self):
        self._it = iter(self._events)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


def _make_custom_tool_stream(
    name: str, payload: str, stop_reason: str = "tool_use"
) -> list[dict]:
    return [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockStart": {
                "start": {"toolUse": {"toolUseId": "tool-1", "name": name}},
                "contentBlockIndex": 0,
            }
        },
        {"contentBlockDelta": {"delta": {"toolUse": {"input": payload}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": stop_reason}},
    ]


@pytest.mark.parametrize(
    ("payload", "stop_reason"),
    [
        ('{"city":"Par', "tool_use"),
        ('{"city":"Par', "max_tokens"),
        ('["Paris"]', "tool_use"),
        ("{}", "max_tokens"),
    ],
)
def test_streaming_invalid_or_truncated_tool_args_does_not_execute_tool(
    payload: str, stop_reason: str
):
    """Sync streaming must reject malformed, non-object, or truncated tool args."""
    llm = _build_completion()
    ran: list[str] = []

    def lookup(city: str = "London") -> str:
        ran.append(city)
        return city

    mock_client = MagicMock()
    mock_client.converse_stream.return_value = {
        "stream": _make_custom_tool_stream("lookup", payload, stop_reason)
    }

    with patch.object(llm, "_get_sync_client", return_value=mock_client):
        with pytest.raises(ValueError):
            llm._handle_streaming_converse(
                messages=[{"role": "user", "content": "Look up Paris"}],
                body={},
                available_functions={"lookup": lookup},
            )

    assert ran == []
    mock_client.converse.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "stop_reason"),
    [
        ('{"city":"Par', "tool_use"),
        ('{"city":"Par', "max_tokens"),
        ('["Paris"]', "tool_use"),
        ("{}", "max_tokens"),
    ],
)
async def test_async_streaming_invalid_or_truncated_tool_args_does_not_execute_tool(
    payload: str, stop_reason: str
):
    """Async streaming must reject malformed, non-object, or truncated tool args."""
    llm = _build_completion()
    ran: list[str] = []

    def lookup(city: str = "London") -> str:
        ran.append(city)
        return city

    mock_async_client = MagicMock()
    mock_async_client.converse_stream = AsyncMock(
        return_value={
            "stream": _AsyncStream(
                _make_custom_tool_stream("lookup", payload, stop_reason)
            )
        }
    )

    with patch.object(
        llm, "_ensure_async_client", new=AsyncMock(return_value=mock_async_client)
    ):
        with pytest.raises(ValueError):
            await llm._ahandle_streaming_converse(
                messages=[{"role": "user", "content": "Look up Paris"}],
                body={},
                available_functions={"lookup": lookup},
            )

    assert ran == []
    mock_async_client.converse.assert_not_called()


def test_streaming_valid_empty_object_allows_default_args():
    """Valid '{}' tool arguments must still execute with default parameter values."""
    llm = _build_completion()
    ran: list[str] = []

    def lookup(city: str = "London") -> str:
        ran.append(city)
        return city

    mock_client = MagicMock()
    mock_client.converse_stream.return_value = {
        "stream": _make_custom_tool_stream("lookup", "{}", "tool_use")
    }
    mock_client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Done"}]}},
        "stopReason": "end_turn",
    }

    with patch.object(llm, "_get_sync_client", return_value=mock_client):
        result = llm._handle_streaming_converse(
            messages=[{"role": "user", "content": "Look up default city"}],
            body={},
            available_functions={"lookup": lookup},
        )

    assert ran == ["London"]
    assert result == "Done"


@pytest.mark.parametrize(
    ("payload", "stop_reason"),
    [
        ('{"value":4', "tool_use"),
        ('{"value":4', "max_tokens"),
        ("[42]", "tool_use"),
    ],
)
def test_streaming_structured_output_rejects_invalid_or_truncated_input(
    payload: str, stop_reason: str
):
    """Streaming structured_output must not return Pydantic defaults on invalid JSON."""

    class Answer(BaseModel):
        value: int = 17

    llm = _build_completion()
    llm.stream = True

    mock_client = MagicMock()
    mock_client.count_tokens.return_value = {"inputTokens": 11}
    mock_client.converse_stream.return_value = {
        "stream": _make_custom_tool_stream("structured_output", payload, stop_reason)
    }

    with patch.object(llm, "_get_sync_client", return_value=mock_client):
        agent = Agent(
            role="Analyst",
            goal="Return a number",
            backstory="You extract numbers.",
            llm=llm,
            max_iter=2,
            max_retry_limit=0,
        )
        with pytest.raises(ValueError):
            agent.kickoff(messages="Return 42", response_format=Answer)


def test_streaming_whitespace_tool_input_treated_as_empty_object():
    """Whitespace-only streamed tool input should behave like empty string -> {}."""
    llm = _build_completion()
    ran: list[str] = []

    def lookup(city: str = "London") -> str:
        ran.append(city)
        return city

    mock_client = MagicMock()
    mock_client.converse_stream.return_value = {
        "stream": _make_custom_tool_stream("lookup", "   ", "tool_use")
    }
    mock_client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Done"}]}},
        "stopReason": "end_turn",
    }

    with patch.object(llm, "_get_sync_client", return_value=mock_client):
        result = llm._handle_streaming_converse(
            messages=[{"role": "user", "content": "Look up default city"}],
            body={},
            available_functions={"lookup": lookup},
        )

    assert ran == ["London"]
    assert result == "Done"


def _make_parallel_tool_stream(
    calls: list[tuple[str, str, str]], stop_reason: str = "tool_use"
) -> list[dict]:
    events: list[dict] = [{"messageStart": {"role": "assistant"}}]
    for idx, (tid, name, payload) in enumerate(calls):
        events.append(
            {
                "contentBlockStart": {
                    "start": {"toolUse": {"toolUseId": tid, "name": name}},
                    "contentBlockIndex": idx,
                }
            }
        )
        events.append({"contentBlockDelta": {"delta": {"toolUse": {"input": payload}}}})
        events.append({"contentBlockStop": {}})
    events.append({"messageStop": {"stopReason": stop_reason}})
    return events


def test_streaming_parallel_tool_calls_execute_in_order():
    """All parallel toolUse blocks must be validated, executed, and appended to messages."""
    llm = _build_completion()
    ran: list[str] = []

    def lookup(city: str) -> str:
        ran.append(city)
        return f"weather:{city}"

    mock_client = MagicMock()
    mock_client.converse_stream.return_value = {
        "stream": _make_parallel_tool_stream(
            [
                ("tool-1", "lookup", '{"city":"Paris"}'),
                ("tool-2", "lookup", '{"city":"Tokyo"}'),
            ]
        )
    }
    mock_client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Both done"}]}},
        "stopReason": "end_turn",
    }
    messages = [{"role": "user", "content": "Check Paris and Tokyo"}]

    with patch.object(llm, "_get_sync_client", return_value=mock_client):
        result = llm._handle_streaming_converse(
            messages=messages,
            body={},
            available_functions={"lookup": lookup},
        )

    assert ran == ["Paris", "Tokyo"]
    assert result == "Both done"
    assert len(messages[-2]["content"]) == 2
    assert len(messages[-1]["content"]) == 2


def test_streaming_parallel_tool_call_malformed_second_block_blocks_execution():
    """A malformed second parallel tool call must raise before executing the first."""
    llm = _build_completion()
    ran: list[str] = []

    def lookup(city: str) -> str:
        ran.append(city)
        return f"weather:{city}"

    mock_client = MagicMock()
    mock_client.converse_stream.return_value = {
        "stream": _make_parallel_tool_stream(
            [
                ("tool-1", "lookup", '{"city":"Paris"}'),
                ("tool-2", "lookup", '{"city":"Tok'),
            ]
        )
    }

    with patch.object(llm, "_get_sync_client", return_value=mock_client):
        with pytest.raises(ValueError):
            llm._handle_streaming_converse(
                messages=[{"role": "user", "content": "Check Paris and Tokyo"}],
                body={},
                available_functions={"lookup": lookup},
            )

    assert ran == []
    mock_client.converse.assert_not_called()
