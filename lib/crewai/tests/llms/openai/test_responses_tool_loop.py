"""Tests for tool calling on the OpenAI Responses API path.

The two APIs express tool calling differently:

    Chat Completions   assistant message with `tool_calls` (content: None),
                       then {"role": "tool", "tool_call_id": ...}
    Responses          flat {"type": "function_call", "call_id", ...} and
                       {"type": "function_call_output", "call_id", "output"} items

Sending the chat shape to /v1/responses is rejected outright:

    Invalid type for 'input[1].content': expected one of an array of objects or
    string, but got null instead.

Verified against the live endpoint: the chat shape 400s, the native items complete.
"""

import base64
from unittest.mock import MagicMock

from crewai_files import ImageFile
import pytest

from crewai.llm import LLM
from crewai.llms.providers.openai import completion
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.utilities.agent_utils import extract_tool_call_info, is_tool_call_list


# A valid 1x1 PNG.
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)

# The shape OpenAICompletion._extract_function_calls_from_response builds from a
# Responses payload: no nested "function" object, no "input".
RESPONSES_TOOL_CALL = {
    "id": "call_abc",
    "name": "multiply",
    "arguments": '{"a": 17, "b": 23}',
}

# A raw Responses `function_call` output item, as returned by the API. Note that
# "id" and "call_id" are different values -- the matching function_call_output must
# reference "call_id".
RAW_RESPONSES_ITEM = {
    "type": "function_call",
    "id": "fc_0adeb715c5d740c7006a65ccb7",
    "call_id": "call_dEoHFrYnOgWYvk17FymdcDZ5",
    "name": "multiply",
    "arguments": '{"a": 17, "b": 23}',
    "status": "completed",
}


def build(model: str = "gpt-5.5", **kwargs) -> OpenAICompletion:
    return OpenAICompletion(model=model, api_key="sk-test", api="responses", **kwargs)


class TestToolCallRecognition:
    """The executor must recognize Responses-shaped tool calls."""

    def test_recognizes_responses_shape(self):
        assert is_tool_call_list([RESPONSES_TOOL_CALL])

    def test_extracts_arguments_from_top_level(self):
        """Previously fell through to `input` and silently yielded {}."""
        call_id, name, args = extract_tool_call_info(RESPONSES_TOOL_CALL)

        assert call_id == "call_abc"
        assert name == "multiply"
        assert args == '{"a": 17, "b": 23}'

    @pytest.mark.parametrize(
        ("tool_call", "expected_args"),
        [
            (
                {"id": "c", "function": {"name": "f", "arguments": '{"x":1}'}},
                '{"x":1}',
            ),
            ({"toolUseId": "c", "name": "f", "input": {"x": 1}}, {"x": 1}),
        ],
    )
    def test_other_provider_shapes_still_work(self, tool_call, expected_args):
        """Chat Completions and Bedrock shapes must be unaffected."""
        assert is_tool_call_list([tool_call])
        assert extract_tool_call_info(tool_call)[2] == expected_args

    def test_raw_responses_item_uses_call_id_not_item_id(self):
        """A raw function_call item carries both; only call_id can be correlated.

        function_call_output must reference call_id, so picking up the item's own
        "id" (fc_...) would produce a tool result the model can't match to its
        invocation.
        """
        call_id, name, args = extract_tool_call_info(RAW_RESPONSES_ITEM)

        assert call_id == "call_dEoHFrYnOgWYvk17FymdcDZ5"
        assert call_id != RAW_RESPONSES_ITEM["id"]
        assert name == "multiply"
        assert args == '{"a": 17, "b": 23}'


class TestResponsesInputTranslation:
    """Chat-format tool messages must become native Responses items."""

    def test_assistant_tool_calls_become_function_call_items(self):
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "multiply", "arguments": '{"a":17,"b":23}'},
                }
            ],
        }

        assert OpenAICompletion._to_responses_input(message) == [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "multiply",
                "arguments": '{"a":17,"b":23}',
            }
        ]

    def test_tool_result_becomes_function_call_output(self):
        message = {"role": "tool", "tool_call_id": "call_1", "content": "391"}

        assert OpenAICompletion._to_responses_input(message) == [
            {"type": "function_call_output", "call_id": "call_1", "output": "391"}
        ]

    def test_assistant_text_alongside_tool_calls_is_preserved(self):
        message = {
            "role": "assistant",
            "content": "Let me calculate.",
            "tool_calls": [
                {"id": "c1", "function": {"name": "multiply", "arguments": "{}"}}
            ],
        }

        items = OpenAICompletion._to_responses_input(message)

        assert items[0] == {"role": "assistant", "content": "Let me calculate."}
        assert items[1]["type"] == "function_call"

    def test_parallel_tool_calls_become_separate_items(self):
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "function": {"name": "multiply", "arguments": "{}"}},
                {"id": "c2", "function": {"name": "add", "arguments": "{}"}},
            ],
        }

        items = OpenAICompletion._to_responses_input(message)

        assert [i["call_id"] for i in items] == ["c1", "c2"]

    @pytest.mark.parametrize(
        "message",
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
    )
    def test_messages_without_tool_calls_pass_through(self, message):
        assert OpenAICompletion._to_responses_input(message) == [message]

    def test_non_string_tool_output_is_coerced(self):
        """Tool results arrive as ints, dicts, etc. The API requires a string."""
        message = {"role": "tool", "tool_call_id": "c1", "content": 391}

        assert OpenAICompletion._to_responses_input(message)[0]["output"] == "391"

    def test_call_and_output_ids_round_trip(self):
        """The id extracted from a call must be the one sent back with its result.

        This is the correlation the API relies on: a function_call_output whose
        call_id doesn't match an emitted function_call is rejected or ignored.
        """
        call_id, name, args = extract_tool_call_info(RAW_RESPONSES_ITEM)

        assistant = OpenAICompletion._to_responses_input(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": call_id, "function": {"name": name, "arguments": args}}
                ],
            }
        )
        result = OpenAICompletion._to_responses_input(
            {"role": "tool", "tool_call_id": call_id, "content": "391"}
        )

        assert assistant[0]["call_id"] == result[0]["call_id"] == call_id


class TestPreparedParams:
    """End-to-end shape of the `input` list handed to the Responses API."""

    def test_tool_conversation_produces_valid_input(self):
        llm = build()
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "multiply 17 and 23"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "multiply", "arguments": '{"a":17,"b":23}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "391"},
        ]

        params = llm._prepare_responses_params(messages)

        assert params["instructions"] == "You are helpful."
        assert [item.get("type") or item["role"] for item in params["input"]] == [
            "user",
            "function_call",
            "function_call_output",
        ]
        # The rejected shape was an item carrying an explicit content: None.
        # function_call items have no content key at all, which is valid.
        assert not any(
            "content" in item and item["content"] is None for item in params["input"]
        )


class TestResponsesContentParts:
    """Chat-format content parts are rejected by /v1/responses:

        Invalid value: 'text'. Supported values are: 'input_text', 'input_image', ...
        'param': 'input[5].content[0].type'

    A message with files arrives with its text as a chat part next to the
    file's Responses part, so each is translated on the way in.
    """

    def test_user_text_and_image_parts_become_input_parts(self):
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Didn't you find this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}},
            ],
        }

        assert OpenAICompletion._to_responses_input(message) == [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Didn't you find this?"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "high"},
                ],
            }
        ]

    def test_assistant_text_parts_become_output_text(self):
        message = {"role": "assistant", "content": [{"type": "text", "text": "Here it is."}]}

        assert OpenAICompletion._to_responses_input(message)[0]["content"] == [
            {"type": "output_text", "text": "Here it is."}
        ]

    def test_assistant_text_parts_beside_tool_calls_become_output_text(self):
        message = {
            "role": "assistant",
            "content": [{"type": "text", "text": "Let me look."}],
            "tool_calls": [
                {"id": "c1", "function": {"name": "search", "arguments": "{}"}}
            ],
        }

        assert OpenAICompletion._to_responses_input(message) == [
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Let me look."}],
            },
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "search",
                "arguments": "{}",
            },
        ]

    def test_file_part_becomes_input_file(self):
        message = {
            "role": "user",
            "content": [{"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,AAAA"}}],
        }

        assert OpenAICompletion._to_responses_input(message)[0]["content"] == [
            {"type": "input_file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,AAAA"}
        ]

    def test_responses_parts_pass_through(self):
        content = [
            {"type": "input_text", "text": "Look"},
            {"type": "input_image", "image_url": "https://example.com/a.png"},
        ]
        message = {"role": "user", "content": content}

        assert OpenAICompletion._to_responses_input(message) == [{"role": "user", "content": content}]

    def test_message_is_not_changed_in_place(self):
        """The executor reuses its messages across calls in a tool loop."""
        message = {"role": "user", "content": [{"type": "text", "text": "hi"}]}

        OpenAICompletion._to_responses_input(message)

        assert message["content"] == [{"type": "text", "text": "hi"}]

    def test_prepared_params_hold_no_chat_parts(self):
        """The whole request, as built from a conversation with a picture in it."""
        llm = OpenAICompletion(model="gpt-4o", api="responses")
        params = llm._prepare_responses_params(
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "And this?"},
                        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                    ],
                },
            ]
        )

        types = [p["type"] for m in params["input"] if isinstance(m.get("content"), list) for p in m["content"]]
        assert types == ["input_text", "input_image"]

    @pytest.mark.parametrize("path", ["switched to responses", "azure", "token count"])
    def test_every_route_to_responses_translates_a_picture(self, monkeypatch, path):
        """The picture is labelled for the API that was set, not where it ends up."""
        picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        chat_parts = {
            "role": "user",
            "content": [{"type": "text", "text": "What color is this?"}, picture],
        }
        sent = []
        monkeypatch.setattr(completion, "_LEARNED_RESPONSES_ONLY_MODELS", set())
        monkeypatch.setattr(
            OpenAICompletion,
            "_handle_responses",
            lambda self, params, **_: sent.append(params) or "Red",
        )
        llm = OpenAICompletion(model="gpt-6.3-astra", api_key="test")

        if path == "switched to responses":
            assert llm.api == "completions"
            llm._remember_responses_only_model()
            attached = {
                "role": "user",
                "content": "What color is this?",
                "files": {"pic": ImageFile(source=PIXEL)},
            }
            assert llm.call([attached]) == "Red"
        elif path == "azure":
            pytest.importorskip("azure.ai.inference")
            azure = LLM(
                model="azure/gpt-6-luna",
                api="responses",
                api_key="test",
                endpoint="https://test.openai.azure.com",
            )
            assert azure.call([chat_parts]) == "Red"
        else:
            client = MagicMock()
            client.responses.input_tokens.count.side_effect = lambda **params: (
                sent.append(params) or MagicMock(input_tokens=7)
            )
            monkeypatch.setattr(OpenAICompletion, "_get_sync_client", lambda _: client)
            assert llm.get_input_tokens_count([chat_parts]) == 7

        parts = sent[0]["input"][-1]["content"]
        assert [part["type"] for part in parts] == ["input_text", "input_image"]
        assert parts[1]["image_url"].startswith("data:image/png;base64,")
