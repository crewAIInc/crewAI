"""Regression tests for the provider-agnostic prompt-cache breakpoint flag."""

from __future__ import annotations

from crewai.llm import LLM
from crewai.llms.cache import (
    CACHE_BREAKPOINT_KEY,
    mark_cache_breakpoint,
    strip_cache_breakpoint,
)
from crewai.llms.providers.anthropic.completion import AnthropicCompletion
from crewai.llms.providers.openai.completion import OpenAICompletion


class TestCacheMarkerHelpers:
    def test_mark_returns_new_dict(self) -> None:
        original = {"role": "user", "content": "hi"}
        marked = mark_cache_breakpoint(original)
        assert marked[CACHE_BREAKPOINT_KEY] is True
        # Marker must NOT bleed back into the caller's dict — callers may
        assert CACHE_BREAKPOINT_KEY not in original

    def test_strip_is_idempotent(self) -> None:
        msg = {"role": "user", "content": "hi", CACHE_BREAKPOINT_KEY: True}
        strip_cache_breakpoint(msg)
        assert CACHE_BREAKPOINT_KEY not in msg
        strip_cache_breakpoint(msg)
        assert CACHE_BREAKPOINT_KEY not in msg


class TestBaseFormatDoesNotMutate:
    """The strip-on-format pass must not erase markers from the caller's
    messages list — executors reuse a single list across many LLM calls,
    and mutating it would defeat caching on every iteration after the first.
    """

    def test_repeated_format_preserves_markers(self) -> None:
        llm = OpenAICompletion(model="gpt-4o-mini")
        messages = [
            mark_cache_breakpoint({"role": "system", "content": "stable system"}),
            mark_cache_breakpoint({"role": "user", "content": "stable user"}),
        ]
        first = llm._format_messages(messages)
        assert all(CACHE_BREAKPOINT_KEY not in m for m in first)
        # Original list must STILL carry the markers
        assert messages[0][CACHE_BREAKPOINT_KEY] is True
        assert messages[1][CACHE_BREAKPOINT_KEY] is True
        second = llm._format_messages(messages)
        assert all(CACHE_BREAKPOINT_KEY not in m for m in second)
        assert messages[0][CACHE_BREAKPOINT_KEY] is True
        assert messages[1][CACHE_BREAKPOINT_KEY] is True


class TestAnthropicCacheStamping:
    def test_stamps_system_with_cache_control(self) -> None:
        llm = AnthropicCompletion(model="claude-sonnet-4-5")
        messages = [
            mark_cache_breakpoint({"role": "system", "content": "you are helpful"}),
            mark_cache_breakpoint({"role": "user", "content": "ping"}),
        ]
        formatted, system = llm._format_messages_for_anthropic(messages)
        assert isinstance(system, list)
        assert system[0]["cache_control"] == {"type": "ephemeral"}
        assert system[0]["text"] == "you are helpful"
        last_block = formatted[0]["content"][-1]
        assert last_block["cache_control"] == {"type": "ephemeral"}

    def test_stamps_stable_user_and_the_end_of_the_request(self) -> None:
        """Within a loop, tool results come back as a trailing user message.
        The stable user prompt keeps its mark, matched by content rather than
        position, and the end of the request gets one too: the next call only
        appends to it, so it reads the results gathered so far from the cache.
        """
        llm = AnthropicCompletion(model="claude-sonnet-4-5")
        messages = [
            mark_cache_breakpoint({"role": "system", "content": "you are helpful"}),
            mark_cache_breakpoint({"role": "user", "content": "stable task prompt"}),
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_1",
                        "function": {"name": "ping", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc_1", "content": "volatile tool result"},
        ]
        formatted, _system = llm._format_messages_for_anthropic(messages)
        stable = next(
            fm
            for fm in formatted
            if fm["role"] == "user"
            and isinstance(fm["content"], list)
            and any(
                isinstance(b, dict)
                and b.get("type") == "text"
                and b.get("text") == "stable task prompt"
                for b in fm["content"]
            )
        )
        text_block = next(
            b for b in stable["content"] if isinstance(b, dict) and b.get("type") == "text"
        )
        assert text_block.get("cache_control") == {"type": "ephemeral"}
        # The request ends with the tool result, which carries the last mark.
        assert formatted[-1]["content"][-1]["type"] == "tool_result"
        assert formatted[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        stamped = [
            block
            for fm in formatted
            if isinstance(fm["content"], list)
            for block in fm["content"]
            if "cache_control" in block
        ]
        assert len(stamped) == 2

    def test_end_mark_counts_marks_placed_and_stays_within_four(self) -> None:
        """Markers that land on one block take one of Claude's four marks, so
        the end of the request still gets its own; distinct ones that fill
        all four leave it out.
        """
        llm = AnthropicCompletion(model="claude-sonnet-4-5")

        def request(contents: list[str]) -> list[dict]:
            messages: list[dict] = [
                mark_cache_breakpoint({"role": "system", "content": "you are helpful"})
            ]
            for content in contents:
                messages.append(
                    mark_cache_breakpoint({"role": "user", "content": content})
                )
                messages.append({"role": "assistant", "content": "noted"})
            messages.append({"role": "user", "content": "the newest message"})
            return messages

        def marks(formatted: list[dict]) -> list[str]:
            return [
                block["text"]
                for fm in formatted
                if isinstance(fm["content"], list)
                for block in fm["content"]
                if "cache_control" in block
            ]

        same, _system = llm._format_messages_for_anthropic(request(["x", "x", "x"]))
        assert marks(same) == ["x", "the newest message"]

        distinct, _system = llm._format_messages_for_anthropic(request(["a", "b", "c"]))
        assert marks(distinct) == ["a", "b", "c"]

    def test_system_mark_alone_leaves_the_messages_unmarked(self) -> None:
        """A call that marks only its system prompt is often a one-off: the
        end of its request is not marked, so it pays for no cache write it
        will never read.
        """
        llm = AnthropicCompletion(model="claude-sonnet-4-5")
        messages = [
            mark_cache_breakpoint({"role": "system", "content": "you are helpful"}),
            {"role": "user", "content": "ping"},
        ]
        formatted, system = llm._format_messages_for_anthropic(messages)
        assert isinstance(system, list)
        assert formatted == [{"role": "user", "content": "ping"}]

    def test_assistant_marker_is_ignored(self) -> None:
        """Markers on assistant messages have no stable stamp target after
        Anthropic's role coalescing, so they should be silently ignored
        rather than collected and then dropped on a mismatch.
        """
        llm = AnthropicCompletion(model="claude-sonnet-4-5")
        messages = [
            mark_cache_breakpoint({"role": "system", "content": "you are helpful"}),
            mark_cache_breakpoint(
                {"role": "assistant", "content": "I will help you out."}
            ),
            {"role": "user", "content": "ping"},
        ]
        formatted, system = llm._format_messages_for_anthropic(messages)
        # System still cached
        assert isinstance(system, list)
        # No user message was marked → no user message should carry cache_control
        for fm in formatted:
            if fm.get("role") != "user":
                continue
            content = fm.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        assert "cache_control" not in block

    def test_list_content_user_marker_matches(self) -> None:
        """A pre-formatted user message with a single text block should still
        match against the post-format user message.
        """
        llm = AnthropicCompletion(model="claude-sonnet-4-5")
        messages = [
            mark_cache_breakpoint(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "stable list prompt"}],
                }
            ),
        ]
        formatted, _system = llm._format_messages_for_anthropic(messages)
        user_msg = next(fm for fm in formatted if fm["role"] == "user")
        content = user_msg["content"]
        assert isinstance(content, list)
        text_block = next(b for b in content if isinstance(b, dict) and b.get("type") == "text")
        assert text_block.get("cache_control") == {"type": "ephemeral"}

    def test_stamps_marked_user_when_earlier_user_has_same_text(self) -> None:
        llm = AnthropicCompletion(model="claude-sonnet-4-5")
        messages = [
            {"role": "user", "content": "Continue"},
            {"role": "assistant", "content": "Here is part two."},
            mark_cache_breakpoint({"role": "user", "content": "Continue"}),
        ]
        formatted, _system = llm._format_messages_for_anthropic(messages)
        assert formatted[0] == {"role": "user", "content": "Continue"}
        assert formatted[2]["content"] == [
            {
                "type": "text",
                "text": "Continue",
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def test_unmarked_messages_get_no_cache_control(self) -> None:
        llm = AnthropicCompletion(model="claude-sonnet-4-5")
        messages = [
            {"role": "system", "content": "no caching here"},
            {"role": "user", "content": "no caching here either"},
        ]
        formatted, system = llm._format_messages_for_anthropic(messages)
        # No marker → system stays a plain string (no content-block conversion)
        assert isinstance(system, str)
        # No marker → no cache_control anywhere in formatted messages
        for fm in formatted:
            content = fm.get("content")
            if isinstance(content, list):
                for block in content:
                    assert "cache_control" not in block


class TestNonAnthropicStripsMarker:
    def test_openai_format_strips_marker_from_wire_payload(self) -> None:
        llm = OpenAICompletion(model="gpt-4o-mini")
        messages = [
            mark_cache_breakpoint({"role": "system", "content": "stable"}),
            mark_cache_breakpoint({"role": "user", "content": "hi"}),
        ]
        formatted = llm._format_messages(messages)
        for m in formatted:
            assert CACHE_BREAKPOINT_KEY not in m


class TestLiteLLMStripsMarker:
    """The LiteLLM fallback forwards messages verbatim, so a leaked marker
    reaches strict providers (e.g. Groq) and fails the whole request.
    """

    def test_prepare_completion_params_strips_marker(self) -> None:
        llm = LLM(model="groq/openai/gpt-oss-20b", is_litellm=True)
        messages = [
            mark_cache_breakpoint({"role": "system", "content": "stable system"}),
            mark_cache_breakpoint({"role": "user", "content": "stable user"}),
            {"role": "user", "content": "unmarked"},
        ]
        params = llm._prepare_completion_params(messages)
        assert len(params["messages"]) == 3
        assert all(CACHE_BREAKPOINT_KEY not in m for m in params["messages"])

    def test_prepare_completion_params_preserves_markers_in_input(self) -> None:
        llm = LLM(model="groq/openai/gpt-oss-20b", is_litellm=True)
        messages = [
            mark_cache_breakpoint({"role": "system", "content": "stable system"}),
            mark_cache_breakpoint({"role": "user", "content": "stable user"}),
        ]
        for _ in range(2):
            llm._prepare_completion_params(messages)
            assert messages[0][CACHE_BREAKPOINT_KEY] is True
            assert messages[1][CACHE_BREAKPOINT_KEY] is True
