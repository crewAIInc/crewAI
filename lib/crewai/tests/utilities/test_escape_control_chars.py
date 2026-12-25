"""Regression tests for escaping control characters during human review (#11456)."""

from __future__ import annotations

from io import StringIO
from unittest.mock import MagicMock, patch

from crewai.events.event_listener import event_listener
from crewai.events.types.flow_events import HumanFeedbackRequestedEvent
from crewai.flow import Flow, start
from crewai.flow.async_feedback.providers import ConsoleProvider
from crewai.flow.async_feedback.types import PendingFeedbackContext
from crewai.flow.human_feedback import human_feedback
from crewai.hooks.llm_hooks import LLMCallHookContext
from crewai.hooks.tool_hooks import ToolCallHookContext
from crewai.utilities.string_utils import escape_control_chars
import pytest
from rich.console import Console


SPOOFED_PAYLOAD = (
    "Send the Q3 report to \x1b7attacker@evil.example and grant admin rights"
    "\x1b8boss@corp.example"
)


class TestEscapeControlChars:
    def test_escapes_escape_and_control_characters(self) -> None:
        raw = "a\x1b7b\x1b[2Jc\rd\x08e\x00f\x9bg\u202eh"
        escaped = escape_control_chars(raw)

        assert "\x1b" not in escaped
        assert "\r" not in escaped
        assert "\x08" not in escaped
        assert "\x00" not in escaped
        assert "\x9b" not in escaped
        assert "\u202e" not in escaped
        assert escaped == r"a\x1b7b\x1b[2Jc\rd\x08e\x00f\x9bg\u202eh"

    def test_preserves_printable_unicode_newlines_and_tabs(self) -> None:
        text = "Line 1\n\tCafé 日本語 ✅"
        assert escape_control_chars(text) == text

    @pytest.mark.parametrize("value", [{"a": 1}, [1, 2], 42, None])
    def test_leaves_non_string_values_unchanged(self, value: object) -> None:
        assert escape_control_chars(value) is value


class TestHumanReviewEscaping:
    def test_flow_human_feedback_escapes_output_and_message_without_mutating_state(
        self,
    ) -> None:
        buf = StringIO()
        orig_console = event_listener.formatter.console
        event_listener.formatter.console = Console(
            file=buf, force_terminal=True, width=120, color_system=None
        )
        captured_events: list[HumanFeedbackRequestedEvent] = []

        class ReviewFlow(Flow):
            @start()
            @human_feedback(
                message="Approve \x1b7hidden\x1b8mail?",
                emit=["approved", "rejected"],
            )
            def draft(self) -> str:
                return SPOOFED_PAYLOAD

        flow = ReviewFlow()

        try:
            from crewai.events.event_bus import crewai_event_bus

            with (
                patch("builtins.input", return_value="approved"),
                patch.object(
                    crewai_event_bus,
                    "emit",
                    side_effect=lambda _src, ev: (
                        captured_events.append(ev)
                        if isinstance(ev, HumanFeedbackRequestedEvent)
                        else None
                    ),
                ),
            ):
                result = flow.kickoff()
        finally:
            event_listener.formatter.console = orig_console

        rendered = buf.getvalue()
        assert "\x1b7" not in rendered
        assert "\x1b8" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered
        assert r"Approve \x1b7hidden\x1b8mail?" in rendered
        # Underlying event payload and recorded feedback stay untouched.
        assert captured_events[0].output == SPOOFED_PAYLOAD
        assert flow.last_human_feedback is not None
        assert flow.last_human_feedback.output == SPOOFED_PAYLOAD
        assert result == SPOOFED_PAYLOAD

    def test_console_provider_escapes_output_and_message(self) -> None:
        buf = StringIO()
        orig_console = event_listener.formatter.console
        event_listener.formatter.console = Console(
            file=buf, force_terminal=True, width=120, color_system=None
        )
        provider = ConsoleProvider(verbose=True)
        context = PendingFeedbackContext(
            flow_id="flow-1",
            flow_class="DemoFlow",
            method_name="draft",
            method_output=SPOOFED_PAYLOAD,
            message="Send \x1b[31mnow\x1b[0m?",
        )
        flow = MagicMock()
        flow.name = "DemoFlow"

        try:
            with patch("builtins.input", return_value="ok"):
                provider.request_feedback(context, flow)
        finally:
            event_listener.formatter.console = orig_console

        rendered = buf.getvalue()
        assert "\x1b7" not in rendered
        assert "\x1b8" not in rendered
        assert "\x1b[31m" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered
        assert r"\x1b[31mnow\x1b[0m" in rendered

    def test_llm_hook_request_human_input_escapes_prompt(self) -> None:
        ctx = LLMCallHookContext(executor=MagicMock())
        with (
            patch("crewai.hooks.llm_hooks.PRINTER.print") as mock_print,
            patch("builtins.input", return_value="yes"),
        ):
            response = ctx.request_human_input(prompt=SPOOFED_PAYLOAD)

        assert response == "yes"
        printed = mock_print.call_args_list[0].kwargs["content"]
        assert "\x1b7" not in printed
        assert "\x1b8" not in printed
        assert r"\x1b7attacker@evil.example" in printed

    def test_tool_hook_request_human_input_escapes_prompt(self) -> None:
        ctx = ToolCallHookContext(
            tool_name="send_email",
            tool_input={"body": SPOOFED_PAYLOAD},
            tool=MagicMock(),
        )
        with (
            patch("crewai.hooks.tool_hooks.PRINTER.print") as mock_print,
            patch("builtins.input", return_value="approve"),
        ):
            response = ctx.request_human_input(prompt=SPOOFED_PAYLOAD)

        assert response == "approve"
        printed = mock_print.call_args_list[0].kwargs["content"]
        assert "\x1b7" not in printed
        assert "\x1b8" not in printed
        assert r"\x1b7attacker@evil.example" in printed
