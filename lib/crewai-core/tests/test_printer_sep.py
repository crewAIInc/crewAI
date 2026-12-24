"""Regression tests for ``Printer.print()`` honoring its ``sep`` argument."""

from __future__ import annotations

import io

from crewai_core.printer import RESET, ColoredText, Printer


def test_print_honors_sep_between_colored_parts() -> None:
    buffer = io.StringIO()

    Printer.print(
        [ColoredText("a", None), ColoredText("b", None)],
        sep=", ",
        end="",
        file=buffer,
    )

    assert buffer.getvalue() == f"a{RESET}, b{RESET}"
