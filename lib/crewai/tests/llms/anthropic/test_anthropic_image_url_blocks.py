"""Regression tests for OpenAI-style image_url conversion in AnthropicCompletion.

Covers https://github.com/crewAIInc/crewAI/issues/9677.
"""

from __future__ import annotations

import copy
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from crewai.llms.providers.anthropic.completion import AnthropicCompletion


def _mock_text_response(text: str = "ok") -> MagicMock:
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = text

    response = MagicMock()
    response.content = [text_block]
    response.usage = MagicMock(
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
    )
    response.stop_reason = "end_turn"
    response.id = "msg_test"
    return response


def _build_llm() -> tuple[AnthropicCompletion, MagicMock, MagicMock]:
    llm = AnthropicCompletion(model="claude-sonnet-4-6", api_key="test-key")
    sync_client = MagicMock()
    sync_client.messages.create.return_value = _mock_text_response()
    async_client = MagicMock()
    async_client.messages.create = AsyncMock(return_value=_mock_text_response())
    llm._client = sync_client
    llm._async_client = async_client
    return llm, sync_client, async_client


def _url_image(url: str) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "url", "url": url}}


def test_https_image_url_in_user_message_becomes_anthropic_url_source() -> None:
    llm, sync_client, _ = _build_llm()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this chart"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/Chart.PNG?Token=AbC"},
                },
            ],
        }
    ]
    original = copy.deepcopy(messages)

    assert llm.call(messages) == "ok"

    sent = sync_client.messages.create.call_args.kwargs["messages"]
    assert sent == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this chart"},
                _url_image("https://example.com/Chart.PNG?Token=AbC"),
            ],
        }
    ]
    assert messages == original


@pytest.mark.asyncio
async def test_http_and_string_shorthand_image_url_in_acall() -> None:
    llm, _, async_client = _build_llm()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "http://example.com/a.jpg"}},
                {"type": "image_url", "image_url": "HTTPS://example.com/b.png"},
            ],
        }
    ]

    assert await llm.acall(messages) == "ok"

    sent = async_client.messages.create.call_args.kwargs["messages"]
    assert sent[0]["content"] == [
        _url_image("http://example.com/a.jpg"),
        _url_image("HTTPS://example.com/b.png"),
    ]


def test_https_image_url_in_tool_result_becomes_anthropic_url_source() -> None:
    llm, sync_client, _ = _build_llm()
    messages = [
        {"role": "user", "content": "Fetch the screenshot"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "screenshot", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_1",
            "content": [
                {"type": "text", "text": "Captured screenshot"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/screen.png"},
                },
            ],
        },
    ]

    assert llm.call(messages) == "ok"

    sent = sync_client.messages.create.call_args.kwargs["messages"]
    tool_result = sent[2]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["content"] == [
        {"type": "text", "text": "Captured screenshot"},
        _url_image("https://example.com/screen.png"),
    ]


@pytest.mark.parametrize(
    ("url", "media_type"),
    [
        ("data:image/png;base64,AAAA", "image/png"),
        ("data:image/jpeg;charset=utf-8;base64,BBBB", "image/jpeg"),
        ("data:;base64,CCCC", "image/png"),
    ],
)
def test_data_uri_media_type_is_normalized(url: str, media_type: str) -> None:
    converted = AnthropicCompletion._convert_image_blocks(
        [{"type": "image_url", "image_url": {"url": url}}]
    )
    assert converted == [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": url.split(";base64,", 1)[1],
            },
        }
    ]


def test_missing_url_does_not_raise_and_unknown_scheme_is_left_alone() -> None:
    blocks = [
        {"type": "image_url", "image_url": {"url": None}},
        {"type": "image_url", "image_url": {"url": "ftp://example.com/a.png"}},
        {"type": "text", "text": "unchanged"},
    ]
    assert AnthropicCompletion._convert_image_blocks(blocks) == blocks


def test_cache_control_on_image_url_block_is_preserved() -> None:
    converted = AnthropicCompletion._convert_image_blocks(
        [
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/a.png"},
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )
    assert converted == [
        {**_url_image("https://example.com/a.png"), "cache_control": {"type": "ephemeral"}}
    ]
