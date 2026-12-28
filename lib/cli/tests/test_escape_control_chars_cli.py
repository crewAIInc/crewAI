"""Regression tests for control-character escaping in crewai_cli renderers (#11456)."""

from __future__ import annotations

from io import StringIO
import json
from types import SimpleNamespace
from unittest.mock import patch

from crewai_cli.crew_run_tui import (
    _escape_control_chars,
    _escape_markdown_for_terminal,
)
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

    def test_markdown_entity_bypass_is_neutralized_in_both_summaries(self) -> None:
        entity_payload = (
            "A & B &#27;7attacker@evil.example&#27;8 "
            "&#x1b;[2J &#13;cr &#155;c1 &#8238;bidi"
        )
        assert _escape_markdown_for_terminal(entity_payload).startswith("A & B &amp;")

        for summary_fn in (_print_post_tui_summary, _print_flow_post_tui_summary):
            buf = StringIO()
            app = SimpleNamespace(
                _elapsed_frozen=1.0,
                _start_time=0.0,
                _output_tokens=1,
                _live_out_tokens=0,
                _input_tokens=1,
                _status="completed",
                _total_tasks=1,
                _crew_name="Demo",
                _final_output=entity_payload,
                _error=None,
            )

            def make_console(*args, _buf=buf, **kwargs) -> Console:
                return Console(
                    file=_buf, force_terminal=False, width=200, color_system=None
                )

            with (
                patch("rich.console.Console", side_effect=make_console),
                patch("crewai_cli.run_crew._print_evaluation_line"),
            ):
                summary_fn(app)  # type: ignore[arg-type]

            rendered = buf.getvalue()
            for ch in ("\x1b", "\r", "\x9b", "\u202e"):
                assert ch not in rendered
            assert "A & B" in rendered
            assert "&#27;7attacker@evil.example&#27;8" in rendered

    def test_tui_escape_helper_covers_json_decoded_controls(self) -> None:
        raw_json = json.dumps(
            {"cmd": "\x1b7hidden\x1b8\x9bc1\u202ebidi"}, ensure_ascii=False
        )
        escaped = _escape_control_chars(raw_json)
        for ch in ("\x1b", "\x9b", "\u202e"):
            assert ch not in escaped
        assert r"\u001b7hidden\u001b8" in escaped
        assert r"\x9bc1" in escaped
        assert r"\u202ebidi" in escaped

    def test_render_main_content_escapes_plan_step_number_preserving_lookup(
        self,
    ) -> None:
        from crewai_cli.crew_run_tui import CrewRunApp
        from rich.text import Text

        evil_sn = "\x1b71\x1b8\u202e"
        captured: list[Text] = []

        class FakeWidget:
            def update(self, content: Text) -> None:
                captured.append(content)

        app = object.__new__(CrewRunApp)
        app._is_conversational = False
        app._status = "running"
        app._current_step = None
        app._is_streaming = False
        app._streaming_text = ""
        app._final_output = None
        app._plan = {
            "plan": "Test Plan",
            "steps": [
                {"step_number": evil_sn, "description": "spoofed step"},
                {"step_number": 2, "description": "normal step"},
            ],
        }
        app._plan_step_status = {evil_sn: "failed", 2: "done"}

        with patch.object(app, "query_one", return_value=FakeWidget()):
            app._render_main_content()

        assert len(captured) == 1
        plain = captured[0].plain
        assert "\x1b" not in plain
        assert "\u202e" not in plain
        assert r"✘ \x1b71\x1b8\u202e. spoofed step" in plain
        assert "✔ 2. normal step" in plain

    def test_render_task_header_and_evaluation_line_escape_controls(self) -> None:
        from crewai_cli.crew_run_tui import CrewRunApp
        from crewai_cli.run_crew import _print_evaluation_line
        from rich.text import Text

        evil = "bad\x1b7seq\x1b8\x9bc1\u202ebidi"
        captured: list[Text] = []

        class FakeWidget:
            def update(self, content: Text) -> None:
                captured.append(content)

        app = object.__new__(CrewRunApp)
        app._is_conversational = False
        app._flow = None
        app._status = "failed"
        app._error = evil
        app._evaluation = None

        with patch.object(app, "query_one", return_value=FakeWidget()):
            app._render_task_header()

        assert len(captured) == 1
        header_plain = captured[0].plain
        for ch in ("\x1b", "\x9b", "\u202e"):
            assert ch not in header_plain
        assert r"\x1b7seq\x1b8\x9bc1\u202ebidi" in header_plain

        buf = StringIO()
        console = Console(file=buf, force_terminal=False, width=300, color_system=None)
        eval_app = SimpleNamespace(
            _evaluation={
                "state": "done",
                "verdict": {"gate": f"pass{evil}"},
                "url": f"https://example.com/{evil}",
                "execution_id": "exec-1",
                "wrote_config": f"cfg/{evil}.yaml",
                "config_held_back": f"held/{evil}",
            }
        )
        with (
            patch(
                "crewai_cli.experimental.eval_crew.trace_url_for",
                return_value=f"https://trace.example/{evil}",
            ),
            patch(
                "crewai_cli.experimental.eval_crew.what_next",
                return_value=None,
            ),
        ):
            _print_evaluation_line(eval_app, console, "#1F7982")  # type: ignore[arg-type]

        rendered = buf.getvalue()
        for ch in ("\x1b", "\x9b", "\u202e"):
            assert ch not in rendered
        assert r"https://example.com/bad\x1b7seq\x1b8\x9bc1\u202ebidi" in rendered
        assert r"https://trace.example/bad\x1b7seq\x1b8\x9bc1\u202ebidi" in rendered
        assert r"cfg/bad\x1b7seq\x1b8\x9bc1\u202ebidi.yaml" in rendered
        assert r"held/bad\x1b7seq\x1b8\x9bc1\u202ebidi" in rendered

    def test_run_agent_escapes_raw_result_and_exception(self) -> None:
        import click
        from crewai_cli.run_agent import run_agent

        evil = f"{SPOOFED_PAYLOAD}\u202ebidi"

        class FakeAgent:
            async def kickoff_async(self, messages=None):
                return SimpleNamespace(raw=evil)

        echoed: list[str] = []
        with (
            patch("crewai_cli.run_agent.load_project_env"),
            patch("crewai_cli.run_agent._drop_blank_api_keys"),
            patch("crewai_cli.run_agent._ask_for_missing_api_key"),
            patch("crewai_cli.run_agent._agent_messages", return_value="hi"),
            patch("crewai.project.load_agent_project", return_value=FakeAgent()),
            patch("click.echo", side_effect=lambda msg, **kw: echoed.append(str(msg))),
        ):
            run_agent(inputs='{"q": "hi"}')

        assert len(echoed) == 1
        assert "\x1b" not in echoed[0]
        assert "\u202e" not in echoed[0]
        assert r"\x1b7attacker@evil.example" in echoed[0]
        assert r"\u202ebidi" in echoed[0]

        class BrokenAgent:
            async def kickoff_async(self, messages=None):
                raise RuntimeError(evil)

        with (
            patch("crewai_cli.run_agent.load_project_env"),
            patch("crewai_cli.run_agent._drop_blank_api_keys"),
            patch("crewai_cli.run_agent._ask_for_missing_api_key"),
            patch("crewai_cli.run_agent._agent_messages", return_value="hi"),
            patch("crewai.project.load_agent_project", return_value=BrokenAgent()),
            pytest.raises(click.ClickException) as exc_info,
        ):
            run_agent(inputs='{"q": "hi"}')

        msg = exc_info.value.message
        assert "\x1b" not in msg
        assert "\u202e" not in msg
        assert r"\x1b7attacker@evil.example" in msg
        assert r"\u202ebidi" in msg

    def test_run_json_crew_without_tui_escapes_exception(self) -> None:
        from contextlib import nullcontext
        from pathlib import Path

        import click
        from crewai_cli.run_crew import _run_json_crew_without_tui

        evil = f"{SPOOFED_PAYLOAD}\x9bc1\u202ebidi"

        class BrokenCrew:
            def kickoff(self, inputs=None):
                raise RuntimeError(evil)

        with (
            patch(
                "crewai_cli.run_crew._json_loading_status",
                return_value=nullcontext(),
            ),
            patch(
                "crewai_cli.run_crew._load_json_crew",
                return_value=(BrokenCrew(), {}),
            ),
            patch("crewai_cli.run_crew._resolve_crew_inputs", return_value={}),
            pytest.raises(click.ClickException) as exc_info,
        ):
            _run_json_crew_without_tui(Path("crew.json"), None)

        msg = exc_info.value.message
        for ch in ("\x1b", "\x9b", "\u202e"):
            assert ch not in msg
        assert r"\x1b7attacker@evil.example" in msg
        assert r"\x9bc1\u202ebidi" in msg
