"""Regression tests for escaping control characters during human review (#11456)."""

from __future__ import annotations

from io import StringIO
from unittest.mock import MagicMock, patch

from crewai.agents.parser import AgentFinish
from crewai.crews.crew_output import CrewOutput
from crewai.events.event_listener import event_listener
from crewai.events.types.flow_events import HumanFeedbackRequestedEvent
from crewai.events.types.llm_events import LLMCallType
from crewai.events.utils.console_formatter import ConsoleFormatter
from crewai.flow import Flow, start
from crewai.flow.async_feedback.providers import ConsoleProvider
from crewai.flow.async_feedback.types import PendingFeedbackContext
from crewai.flow.human_feedback import human_feedback
from crewai.hooks.llm_hooks import LLMCallHookContext
from crewai.hooks.tool_hooks import ToolCallHookContext
from crewai.lite_agent_output import LiteAgentOutput
from crewai.tasks.task_output import TaskOutput
from crewai.utilities.string_utils import (
    escape_control_chars,
    format_output_for_human_review,
)
import pytest
from rich.console import Console
from rich.text import Text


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

    @pytest.mark.parametrize("value", [{"a": 1}, [1, 2]])
    def test_format_output_for_human_review_preserves_dicts_and_lists(
        self, value: object
    ) -> None:
        assert format_output_for_human_review(value) is value

    def test_format_output_for_human_review_wraps_markup_literally(self) -> None:
        markup_payload = f"[bold red]{SPOOFED_PAYLOAD}[/bold red]"
        formatted = format_output_for_human_review(markup_payload)
        assert isinstance(formatted, Text)
        assert "\x1b" not in formatted.plain
        assert "[bold red]" in formatted.plain
        assert r"\x1b7attacker@evil.example" in formatted.plain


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

    @pytest.mark.parametrize(
        "output_factory",
        [
            lambda: CrewOutput(raw=f"[red]{SPOOFED_PAYLOAD}[/red]"),
            lambda: TaskOutput(
                description="desc",
                agent="agent",
                raw=f"[red]{SPOOFED_PAYLOAD}[/red]",
            ),
            lambda: LiteAgentOutput(
                agent_role="agent",
                raw=f"[red]{SPOOFED_PAYLOAD}[/red]",
            ),
        ],
        ids=["CrewOutput", "TaskOutput", "LiteAgentOutput"],
    )
    def test_flow_human_feedback_escapes_result_objects(self, output_factory) -> None:
        buf = StringIO()
        orig_console = event_listener.formatter.console
        event_listener.formatter.console = Console(
            file=buf, force_terminal=True, width=120, color_system=None
        )
        expected_raw = f"[red]{SPOOFED_PAYLOAD}[/red]"
        result_obj = output_factory()

        class ReviewFlow(Flow):
            @start()
            @human_feedback(message="Approve?", emit=["approved", "rejected"])
            def draft(self):
                return result_obj

        flow = ReviewFlow()
        try:
            with patch("builtins.input", return_value="approved"):
                result = flow.kickoff()
        finally:
            event_listener.formatter.console = orig_console

        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered
        assert "[red]" in rendered
        assert result.raw == expected_raw
        assert result_obj.raw == expected_raw

    @pytest.mark.parametrize(
        "output_factory",
        [
            lambda: CrewOutput(raw=f"[red]{SPOOFED_PAYLOAD}[/red]"),
            lambda: TaskOutput(
                description="desc",
                agent="agent",
                raw=f"[red]{SPOOFED_PAYLOAD}[/red]",
            ),
            lambda: LiteAgentOutput(
                agent_role="agent",
                raw=f"[red]{SPOOFED_PAYLOAD}[/red]",
            ),
        ],
        ids=["CrewOutput", "TaskOutput", "LiteAgentOutput"],
    )
    def test_console_provider_escapes_result_objects(self, output_factory) -> None:
        buf = StringIO()
        orig_console = event_listener.formatter.console
        event_listener.formatter.console = Console(
            file=buf, force_terminal=True, width=120, color_system=None
        )
        expected_raw = f"[red]{SPOOFED_PAYLOAD}[/red]"
        method_output = output_factory()
        provider = ConsoleProvider(verbose=True)
        context = PendingFeedbackContext(
            flow_id="flow-2",
            flow_class="DemoFlow",
            method_name="draft",
            method_output=method_output,
            message="Approve?",
        )
        flow = MagicMock()
        flow.name = "DemoFlow"

        try:
            with patch("builtins.input", return_value="ok"):
                provider.request_feedback(context, flow)
        finally:
            event_listener.formatter.console = orig_console

        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered
        assert "[red]" in rendered
        assert method_output.raw == expected_raw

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

    @pytest.mark.parametrize("call_type", [LLMCallType.LLM_CALL, LLMCallType.TOOL_CALL])
    def test_console_formatter_stream_chunk_escapes_control_chars(
        self, call_type: LLMCallType
    ) -> None:
        buf = StringIO()
        formatter = ConsoleFormatter(verbose=True)
        formatter.console = Console(
            file=buf, force_terminal=False, width=120, color_system=None
        )

        formatter.handle_llm_stream_chunk(SPOOFED_PAYLOAD, call_type=call_type)
        formatter.handle_llm_stream_completed()
        formatter.handle_agent_logs_execution(
            agent_role="Reviewer",
            formatted_answer=AgentFinish(
                thought="", output=SPOOFED_PAYLOAD, text=SPOOFED_PAYLOAD
            ),
            verbose=True,
        )

        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered

    def test_llm_hook_request_human_input_escapes_prompt_and_default_message(
        self,
    ) -> None:
        ctx = LLMCallHookContext(executor=MagicMock())
        default_msg = f"Line 1\n\t{SPOOFED_PAYLOAD}"
        with (
            patch("crewai.hooks.llm_hooks.PRINTER.print") as mock_print,
            patch("builtins.input", return_value="yes"),
        ):
            response = ctx.request_human_input(
                prompt=SPOOFED_PAYLOAD, default_message=default_msg
            )

        assert response == "yes"
        printed_prompt = mock_print.call_args_list[0].kwargs["content"]
        printed_default = mock_print.call_args_list[1].kwargs["content"]
        assert "\x1b7" not in printed_prompt
        assert "\x1b8" not in printed_prompt
        assert r"\x1b7attacker@evil.example" in printed_prompt
        assert "\x1b7" not in printed_default
        assert "\x1b8" not in printed_default
        assert "Line 1\n\t" in printed_default
        assert r"\x1b7attacker@evil.example" in printed_default

    def test_tool_hook_request_human_input_escapes_prompt_and_default_message(
        self,
    ) -> None:
        ctx = ToolCallHookContext(
            tool_name="send_email",
            tool_input={"body": SPOOFED_PAYLOAD},
            tool=MagicMock(),
        )
        default_msg = f"Line 1\n\t{SPOOFED_PAYLOAD}"
        with (
            patch("crewai.hooks.tool_hooks.PRINTER.print") as mock_print,
            patch("builtins.input", return_value="approve"),
        ):
            response = ctx.request_human_input(
                prompt=SPOOFED_PAYLOAD, default_message=default_msg
            )

        assert response == "approve"
        printed_prompt = mock_print.call_args_list[0].kwargs["content"]
        printed_default = mock_print.call_args_list[1].kwargs["content"]
        assert "\x1b7" not in printed_prompt
        assert "\x1b8" not in printed_prompt
        assert r"\x1b7attacker@evil.example" in printed_prompt
        assert "\x1b7" not in printed_default
        assert "\x1b8" not in printed_default
        assert "Line 1\n\t" in printed_default
        assert r"\x1b7attacker@evil.example" in printed_default
