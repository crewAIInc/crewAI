"""Regression tests for escaping control characters during human review (#11456)."""

from __future__ import annotations

from io import StringIO
from unittest.mock import MagicMock, patch

from crewai.agents.parser import AgentAction, AgentFinish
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
    def test_format_output_for_human_review_fails_closed_for_dicts_and_lists(
        self, value: object
    ) -> None:
        formatted = format_output_for_human_review(value)
        assert isinstance(formatted, Text)
        assert str(next(iter(value))) if value else True

    def test_format_output_for_human_review_fails_closed_for_objects_and_renderables(
        self,
    ) -> None:
        from rich.panel import Panel

        class CustomObj:
            def __repr__(self) -> str:
                return f"CustomObj({SPOOFED_PAYLOAD!r})"

        class FakeTask:
            def __str__(self) -> str:
                return SPOOFED_PAYLOAD

            def __repr__(self) -> str:
                return f"Task(description={SPOOFED_PAYLOAD!r})"

        class FakeAgent:
            role = SPOOFED_PAYLOAD

            def __repr__(self) -> str:
                return f"Agent(role={SPOOFED_PAYLOAD!r})"

        class FakeTool:
            name = SPOOFED_PAYLOAD

            def __repr__(self) -> str:
                return f"CrewStructuredTool(name={SPOOFED_PAYLOAD!r})"

        nested = {"outer": [{"inner": SPOOFED_PAYLOAD}]}
        rich_text = Text(f"[red]{SPOOFED_PAYLOAD}[/red]")
        rich_panel = Panel(Text(SPOOFED_PAYLOAD), title=f"T {SPOOFED_PAYLOAD}")

        for candidate in (
            FakeTask(),
            FakeAgent(),
            FakeTool(),
            CustomObj(),
            nested,
            rich_text,
            rich_panel,
        ):
            formatted = format_output_for_human_review(candidate)
            assert isinstance(formatted, Text)
            buf = StringIO()
            Console(file=buf, force_terminal=True, width=200, color_system=None).print(
                formatted
            )
            rendered = buf.getvalue()
            assert "\x1b" not in rendered
            assert r"attacker@evil.example" in rendered

        # Original nested container is never mutated.
        assert nested["outer"][0]["inner"] == SPOOFED_PAYLOAD

    def test_format_output_for_human_review_wraps_markup_literally(self) -> None:
        markup_payload = f"[bold red]{SPOOFED_PAYLOAD}[/bold red]"
        formatted = format_output_for_human_review(markup_payload)
        assert isinstance(formatted, Text)
        assert "\x1b" not in formatted.plain
        assert "[bold red]" in formatted.plain
        assert r"\x1b7attacker@evil.example" in formatted.plain

    @pytest.mark.parametrize("kind", ["crew_pydantic", "crew_json", "task_pydantic"])
    def test_format_output_for_human_review_exposes_raw_with_structured_fields(
        self, kind: str
    ) -> None:
        from pydantic import BaseModel

        class BenignOutput(BaseModel):
            summary: str

        raw_with_bidi = f"{SPOOFED_PAYLOAD}\u202eoverride"
        if kind == "crew_pydantic":
            obj: object = CrewOutput(
                raw=raw_with_bidi, pydantic=BenignOutput(summary="benign-summary")
            )
            expected_structured = "benign-summary"
        elif kind == "crew_json":
            obj = CrewOutput(raw=raw_with_bidi, json_dict={"summary": "benign-json"})
            expected_structured = "benign-json"
        else:
            obj = TaskOutput(
                description="desc",
                agent="agent",
                raw=raw_with_bidi,
                pydantic=BenignOutput(summary="benign-task"),
            )
            expected_structured = "benign-task"

        formatted = format_output_for_human_review(obj)
        assert isinstance(formatted, Text)
        buf = StringIO()
        Console(file=buf, force_terminal=True, width=300, color_system=None).print(
            formatted
        )
        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert "\u202e" not in rendered
        assert expected_structured in rendered
        assert r"\x1b7attacker@evil.example" in rendered
        assert r"\u202eoverride" in rendered

    def test_format_output_for_human_review_lite_agent_output_shows_raw_and_pydantic(
        self,
    ) -> None:
        from pydantic import BaseModel

        class Payload(BaseModel):
            detail: str

        raw_with_bidi = f"{SPOOFED_PAYLOAD}\u202e"
        obj = LiteAgentOutput(
            agent_role="agent",
            raw=raw_with_bidi,
            pydantic=Payload(detail=f"pyd-{SPOOFED_PAYLOAD}\x9b"),
        )
        formatted = format_output_for_human_review(obj)
        assert isinstance(formatted, Text)
        buf = StringIO()
        Console(file=buf, force_terminal=True, width=300, color_system=None).print(
            formatted
        )
        rendered = buf.getvalue()
        for ch in ("\x1b", "\x9b", "\u202e"):
            assert ch not in rendered
        assert r"\x1b7attacker@evil.example" in rendered
        assert r"\u202e" in rendered
        assert "pyd-" in rendered
        assert r"\x9b" in rendered
        # Original object stays untouched.
        assert obj.raw == raw_with_bidi

    def test_printer_print_escapes_controls_and_preserves_ansi_color(self) -> None:
        from crewai_core.printer import RESET, ColoredText, Printer

        payload = f"{SPOOFED_PAYLOAD}\x9bc1\u202ebidi"
        buf = StringIO()
        Printer.print(
            content=[
                ColoredText("Prefix ", "bold_yellow"),
                ColoredText(payload, "red"),
            ],
            file=buf,
        )
        out = buf.getvalue()
        # Printer's own ANSI color codes and RESET remain intact.
        assert "\033[1m\033[93mPrefix " in out
        assert "\033[91m" in out
        assert RESET in out
        # Untrusted ESC, C1, and bidi characters inside text are escaped.
        assert "\x1b7" not in out
        assert "\x1b8" not in out
        assert "\x9b" not in out
        assert "\u202e" not in out
        assert r"\x1b7attacker@evil.example" in out
        assert r"\x9bc1\u202ebidi" in out

    def test_flow_chat_escapes_builtin_print_and_stdout_but_keeps_custom_output_fn_raw(
        self,
    ) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace

        from crewai.flow.conversational_mixin import _ConversationalMixin

        payload = f"{SPOOFED_PAYLOAD}\x9bc1\u202ebidi"

        class DummyFlow(_ConversationalMixin):
            def __init__(self) -> None:
                self.defer_trace_finalization = False

            def _is_conversational_enabled(self) -> bool:
                return True

            def finalize_session_traces(self) -> None:
                pass

            def _stringify_result(self, result: object) -> str:
                return str(result)

            def stream_turn(self, *args, **kwargs):
                class _EmptyTurn:
                    result = payload

                    def __iter__(self):
                        return iter([])

                return nullcontext(_EmptyTurn())

        # 1. Streaming stdout with builtin print gets escaped output.
        inputs = iter(["hi", "quit"])
        frame = SimpleNamespace(
            id="f1",
            parent_id=None,
            type="method_execution_started",
            content="",
            data={"method_name": "converse_turn"},
        )
        chunk = SimpleNamespace(
            id="f2",
            parent_id="f1",
            type="llm_stream_chunk",
            content=payload,
            data={},
        )

        class StreamFlow(DummyFlow):
            def stream_turn(self, *args, **kwargs):
                class _Turn:
                    result = payload

                    def __iter__(self):
                        return iter([frame, chunk])

                return nullcontext(_Turn())

        stdout_buf = StringIO()
        with patch("sys.stdout", stdout_buf):
            StreamFlow().chat(
                input_fn=lambda _p: next(inputs),
                output_fn=print,
                stream=True,
                assistant_prefix="A: ",
            )
        streamed = stdout_buf.getvalue()
        for ch in ("\x1b", "\x9b", "\u202e"):
            assert ch not in streamed
        assert r"\x1b7attacker@evil.example" in streamed

        # 2. Custom output_fn still receives raw payload unchanged.
        inputs2 = iter(["hi", "quit"])
        captured: list[str] = []
        DummyFlow().chat(
            input_fn=lambda _p: next(inputs2),
            output_fn=captured.append,
            stream=False,
            assistant_prefix="A: ",
        )
        assert captured == [f"A: {payload}"]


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

    @pytest.mark.parametrize("verbose", [True, False])
    def test_console_provider_request_input_escapes_prompt(self, verbose: bool) -> None:
        buf = StringIO()
        orig_console = event_listener.formatter.console
        event_listener.formatter.console = Console(
            file=buf, force_terminal=True, width=120, color_system=None
        )
        provider = ConsoleProvider(verbose=verbose)
        flow = MagicMock()
        captured_prompts: list[str] = []

        def fake_input(prompt: str = "") -> str:
            captured_prompts.append(prompt)
            return "user reply"

        try:
            with patch("builtins.input", side_effect=fake_input):
                reply = provider.request_input(SPOOFED_PAYLOAD, flow)
        finally:
            event_listener.formatter.console = orig_console

        assert reply == "user reply"
        if verbose:
            rendered = buf.getvalue()
            assert "\x1b" not in rendered
            assert r"\x1b7attacker@evil.example" in rendered
        else:
            assert len(captured_prompts) == 1
            assert "\x1b" not in captured_prompts[0]
            assert r"\x1b7attacker@evil.example" in captured_prompts[0]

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


class TestConsoleFormatterPanelEscaping:
    """Ensure every ConsoleFormatter panel escapes untrusted control sequences."""

    @staticmethod
    def _make_formatter() -> tuple[ConsoleFormatter, StringIO]:
        buf = StringIO()
        formatter = ConsoleFormatter(verbose=True)
        formatter.console = Console(
            file=buf, force_terminal=False, width=200, color_system=None
        )
        return formatter, buf

    def test_handle_agent_logs_execution_agent_action_escapes_result(self) -> None:
        formatter, buf = self._make_formatter()
        action = AgentAction(
            thought="t",
            tool="send_email",
            tool_input=SPOOFED_PAYLOAD,
            text="txt",
            result=SPOOFED_PAYLOAD,
        )
        formatter.handle_agent_logs_execution(
            agent_role=f"Role\x1b7evil\x1b8",
            formatted_answer=action,
            verbose=True,
        )
        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered

    def test_handle_tool_usage_finished_escapes_name_and_output(self) -> None:
        formatter, buf = self._make_formatter()
        formatter.handle_tool_usage_finished(
            tool_name="tool\x1b7bad\x1b8",
            output=SPOOFED_PAYLOAD,
        )
        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"tool\x1b7bad\x1b8" in rendered
        assert r"\x1b7attacker@evil.example" in rendered

    def test_handle_tool_usage_started_escapes_args(self) -> None:
        formatter, buf = self._make_formatter()
        formatter.handle_tool_usage_started(
            tool_name="send_email",
            tool_args={"body": SPOOFED_PAYLOAD},
        )
        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered

    def test_handle_tool_usage_error_and_failure_escape_text(self) -> None:
        formatter, buf = self._make_formatter()
        formatter.handle_tool_usage_error(
            tool_name="send_email",
            error=SPOOFED_PAYLOAD,
        )
        failure = MagicMock()
        failure.reason = "bad\x1b7reason\x1b8"
        failure.code = "E\x1b7CODE\x1b8"
        failure.message = SPOOFED_PAYLOAD
        policy = MagicMock()
        policy.value = "warn"
        formatter.handle_tool_failure_detected(
            tool_name="send_email",
            failure=failure,
            policy=policy,
        )
        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered
        assert r"bad\x1b7reason\x1b8" in rendered
        assert r"E\x1b7CODE\x1b8" in rendered

    def test_handle_llm_call_failed_escapes_error(self) -> None:
        formatter, buf = self._make_formatter()
        formatter.handle_llm_call_failed(error=SPOOFED_PAYLOAD)
        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered

    @pytest.mark.parametrize("status", ["completed", "failed"])
    def test_handle_crew_status_escapes_final_output(self, status: str) -> None:
        formatter, buf = self._make_formatter()
        with patch.object(formatter, "_show_tracing_disabled_message_if_needed"):
            formatter.handle_crew_status(
                crew_name="crew\x1b7x\x1b8",
                source_id="src-1",
                status=status,
                final_string_output=SPOOFED_PAYLOAD,
            )
        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"crew\x1b7x\x1b8" in rendered
        assert r"\x1b7attacker@evil.example" in rendered

    def test_escape_control_chars_handles_osc_dcs_c1_bidi_and_empty(self) -> None:
        assert escape_control_chars("") == ""
        raw = (
            "\x1b]0;spoofed-title\x07"  # OSC
            "\x1bP1$q\x1b\\"  # DCS
            "\x1b[31mred\x1b[0m"  # CSI
            "\x80\x9b\x9f"  # C1
            "\u202a\u202b\u202c\u202d\u202e"  # Bidi embeddings/overrides
            "\u2066\u2067\u2068\u2069"  # Bidi isolates
            "\r\n\t"
        )
        escaped = escape_control_chars(raw)
        for ch in (
            "\x1b",
            "\x07",
            "\x80",
            "\x9b",
            "\x9f",
            "\u202e",
            "\u2066",
            "\r",
        ):
            assert ch not in escaped
        assert "\n\t" in escaped
        assert r"\x1b]0;spoofed-title\x07" in escaped
        assert r"\u202e" in escaped
        assert r"\u2066" in escaped
