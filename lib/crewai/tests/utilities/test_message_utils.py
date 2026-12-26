"""Summary rendering keeps tool calls and Responses-style text parts."""

from crewai.utilities.message_utils import (
    message_content_text,
    messages_content_text,
)


def test_assistant_text_and_tool_calls_both_render():
    rendered = messages_content_text(
        [
            {
                "role": "assistant",
                "content": "Checking Paris.",
                "tool_calls": [{"function": {"name": "weather"}}],
            }
        ]
    )
    assert "Checking Paris." in rendered
    assert "[Called tools: weather]" in rendered


def test_tool_calls_render_without_text():
    rendered = messages_content_text(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"function": {"name": "weather"}}],
            }
        ]
    )
    assert rendered == "[ASSISTANT]: [Called tools: weather]"


def test_input_and_output_text_parts_contribute_text():
    assert (
        message_content_text(
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]}
        )
        == "hi"
    )
    assert (
        message_content_text(
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello"}],
            }
        )
        == "hello"
    )
