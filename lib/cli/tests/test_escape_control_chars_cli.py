"""Regression tests for control-character escaping in crewai_cli renderers (#11456)."""

from __future__ import annotations

from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from crewai_cli.crew_run_tui import _escape_control_chars
from crewai_cli.run_crew import _print_post_tui_summary
from crewai_cli.run_declarative_flow import _print_flow_post_tui_summary
import pytest
from rich.console import Console


SPOOFED_PAYLOAD = (
    "Send report to \x1b7attacker@evil.example and grant admin\x1b8boss@corp.example"
)


class TestCLIEscapeControlChars:
    def test_escapes_ansi_del_c1_and_bidi_sequences(self) -> None:
        raw = "\x1b7a\x1b8b\x1b[2Jc\x7fd\x9be\u202ef\n\tg"
        escaped = _escape_control_chars(raw)

        for ch in ("\x1b", "\x7f", "\x9b", "\u202e"):
            assert ch not in escaped
        assert "\n\t" in escaped
        assert r"\x1b7" in escaped
        assert r"\x1b[2J" in escaped
        assert r"\x7f" in escaped
        assert r"\x9b" in escaped
        assert r"\u202e" in escaped

    @pytest.mark.parametrize("status", ["completed", "failed"])
    def test_run_crew_post_tui_summary_escapes_output_and_error(
        self, status: str
    ) -> None:
        buf = StringIO()
        app = SimpleNamespace(
            _start_time=0.0,
            _output_tokens=1,
            _live_out_tokens=0,
            _input_tokens=1,
            _status=status,
            _total_tasks=1,
            _crew_name="Demo",
            _final_output=SPOOFED_PAYLOAD,
            _error=SPOOFED_PAYLOAD,
        )

        def make_console(*args, **kwargs) -> Console:
            return Console(file=buf, force_terminal=False, width=200, color_system=None)

        with (
            patch("rich.console.Console", side_effect=make_console),
            patch("crewai_cli.run_crew._print_evaluation_line"),
        ):
            _print_post_tui_summary(app)  # type: ignore[arg-type]

        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered

    @pytest.mark.parametrize("status", ["completed", "failed"])
    def test_run_declarative_flow_post_tui_summary_escapes_output_and_error(
        self, status: str
    ) -> None:
        buf = StringIO()
        app = SimpleNamespace(
            _elapsed_frozen=1.0,
            _start_time=0.0,
            _output_tokens=1,
            _live_out_tokens=0,
            _input_tokens=1,
            _status=status,
            _crew_name="DemoFlow",
            _final_output=SPOOFED_PAYLOAD,
            _error=SPOOFED_PAYLOAD,
        )

        def make_console(*args, **kwargs) -> Console:
            return Console(file=buf, force_terminal=False, width=200, color_system=None)

        with (
            patch("rich.console.Console", side_effect=make_console),
            patch("crewai_cli.run_crew._print_evaluation_line"),
        ):
            _print_flow_post_tui_summary(app)

        rendered = buf.getvalue()
        assert "\x1b" not in rendered
        assert r"\x1b7attacker@evil.example" in rendered
