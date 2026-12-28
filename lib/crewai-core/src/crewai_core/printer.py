"""Colored console-output utilities and the shared output-suppression flag."""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, overload


if TYPE_CHECKING:
    from _typeshed import SupportsWrite


_suppress_console_output: ContextVar[bool] = ContextVar(
    "_suppress_console_output", default=False
)


def set_suppress_console_output(suppress: bool) -> object:
    """Toggle suppression of console output for the current context.

    Returns a token that can be passed to ``ContextVar.reset`` to restore the
    previous value.
    """
    return _suppress_console_output.set(suppress)


def should_suppress_console_output() -> bool:
    """Return True if console output should currently be suppressed."""
    return _suppress_console_output.get()


@overload
def escape_control_chars(value: str) -> str: ...


@overload
def escape_control_chars(value: Any) -> Any: ...


def escape_control_chars(value: Any) -> Any:
    """Escape terminal control characters in strings shown to operators.

    Preserves printable characters, newlines, and tabs; escapes all other
    control and non-printable characters (such as ESC, CR, C1 controls, and
    Unicode bidi overrides) using their ASCII escape representation.
    Non-string values are returned unchanged so structured renderers keep
    their normal formatting.
    """
    if not isinstance(value, str):
        return value
    return "".join(
        char if char.isprintable() or char in "\n\t" else ascii(char)[1:-1]
        for char in value
    )


PrinterColor = Literal[
    "purple",
    "bold_purple",
    "green",
    "bold_green",
    "cyan",
    "bold_cyan",
    "magenta",
    "bold_magenta",
    "yellow",
    "bold_yellow",
    "red",
    "blue",
    "bold_blue",
]

_COLOR_CODES: Final[dict[PrinterColor, str]] = {
    "purple": "\033[95m",
    "bold_purple": "\033[1m\033[95m",
    "red": "\033[91m",
    "bold_green": "\033[1m\033[92m",
    "green": "\033[32m",
    "blue": "\033[94m",
    "bold_blue": "\033[1m\033[94m",
    "yellow": "\033[93m",
    "bold_yellow": "\033[1m\033[93m",
    "cyan": "\033[96m",
    "bold_cyan": "\033[1m\033[96m",
    "magenta": "\033[35m",
    "bold_magenta": "\033[1m\033[35m",
}

RESET: Final[str] = "\033[0m"


class ColoredText(NamedTuple):
    """Text plus an optional color, used for multicolor lines."""

    text: str
    color: PrinterColor | None


class Printer:
    """Handles colored console output formatting."""

    @staticmethod
    def print(
        content: str | list[ColoredText],
        color: PrinterColor | None = None,
        sep: str | None = " ",
        end: str | None = "\n",
        file: SupportsWrite[str] | None = None,
        flush: Literal[False] = False,
    ) -> None:
        """Print ``content`` with optional color, honoring suppression context."""
        if should_suppress_console_output():
            return
        if isinstance(content, str):
            content = [ColoredText(content, color)]
        print(
            "".join(
                f"{_COLOR_CODES[c.color] if c.color else ''}"
                f"{escape_control_chars(str(c.text))}{RESET}"
                for c in content
            ),
            sep=sep,
            end=end,
            file=file,
            flush=flush,
        )


PRINTER: Printer = Printer()
