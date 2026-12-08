"""Messages the release tool prints must reach the operator without losing characters.

``crewai[tools]`` is the extra name, but Rich reads any lowercase ``[name]`` in a string as a style
tag and removes it: ``console.print("Updated crewai[tools] dep in pyproject.toml")`` displays
``Updated crewai dep in pyproject.toml``. Two messages in ``cli.py`` spelled the extra that way, so
the release log named a dependency that is not the one it rewrote.

The check covers every literal message the file hands to ``console``, not just those two, because
the failure is invisible in the log that carries it. A span may disappear only when Rich reads it as
a style (``[dim]``, ``[/dim]``) -- that is markup doing its job. Anything else is text the author
wrote, and the operator should see it.
"""

import ast
import io
from pathlib import Path
import re

import pytest
from rich.console import Console
from rich.errors import MarkupError, StyleSyntaxError
from rich.style import Style


CLI = Path(__file__).resolve().parents[1] / "src" / "crewai_devtools" / "cli.py"
BRACKETS = re.compile(r"\[([^\[\]]*)\]")
FILLER = "value"


def _message(node: ast.expr) -> str | None:
    """The text Rich will receive, with interpolated values replaced by a plain placeholder."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                parts.append(FILLER)
            elif isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
        return "".join(parts) if parts else None
    return None


def _console_messages() -> list[tuple[int, str]]:
    """(line, rendered text) for every bracketed literal handed to ``console``."""
    tree = ast.parse(CLI.read_text(encoding="utf-8"))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"print", "rule", "status", "log"}
            and getattr(node.func.value, "id", None) == "console"
        ):
            continue
        args = list(node.args) + [
            kw.value for kw in node.keywords if kw.arg in {"renderable", "title"}
        ]
        for arg in args:
            text = _message(arg)
            if text is not None and BRACKETS.search(text):
                found.append((node.lineno, text))
    return found


def _is_markup(span: str) -> bool:
    """True when Rich reads ``[span]`` as a style rather than as the author's text."""
    try:
        Style.parse(span.lstrip("/"))
    except StyleSyntaxError:
        return False
    return True


def _lost(text: str) -> list[str]:
    """Bracketed spans the author wrote that Rich deletes."""
    buf = io.StringIO()
    try:
        Console(file=buf, width=2000, no_color=True).print(text)
    except MarkupError as exc:
        return [f"<MarkupError: {exc}>"]
    shown = buf.getvalue()
    return [
        span
        for span in BRACKETS.findall(text)
        if f"[{span}]" not in shown and not _is_markup(span)
    ]


def test_the_scan_covers_the_release_messages() -> None:
    messages = _console_messages()
    assert len(messages) >= 20, (
        f"only {len(messages)} messages found -- the scan stopped working"
    )
    extra = [text for _, text in messages if "crewai" in text and "[tools]" in text]
    assert len(extra) >= 2, f"the extra-name messages are not being seen: {extra}"


@pytest.mark.parametrize(
    "line,text", _console_messages(), ids=[str(line) for line, _ in _console_messages()]
)
def test_console_message_keeps_its_brackets(line: int, text: str) -> None:
    lost = _lost(text)
    assert not lost, (
        f"cli.py:{line} loses {lost} when Rich renders it; write "
        r"crewai\[tools] (a backslash before the bracket) or "
        f"rich.markup.escape() for text that is not a style tag: {text!r}"
    )
