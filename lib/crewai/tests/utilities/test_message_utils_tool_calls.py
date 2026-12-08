"""Regression coverage for assistant text accompanying tool calls."""

import pytest

from crewai.utilities.message_utils import messages_content_text


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (None, "[ASSISTANT]: [Called tools: lookup]"),
        ("", "[ASSISTANT]: [Called tools: lookup]"),
        ("Checking.", "[ASSISTANT]: Checking.\n[Called tools: lookup]"),
        (
            [{"type": "text", "text": "Checking."}],
            "[ASSISTANT]: Checking.\n[Called tools: lookup]",
        ),
    ],
)
def test_assistant_tool_calls_preserved(content, expected):
    messages = [
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [{"function": {"name": "lookup"}}],
        }
    ]
    assert messages_content_text(messages) == expected


def test_text_only_unchanged():
    assert messages_content_text(
        [{"role": "assistant", "content": "Done."}]
    ) == "[ASSISTANT]: Done."
