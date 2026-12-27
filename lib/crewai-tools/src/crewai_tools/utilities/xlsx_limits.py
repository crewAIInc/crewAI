"""Ceilings for reading workbooks that may come from an untrusted source.

A workbook is bounded by its size on disk or on the wire, but not by what it
expands into. Two separate ceilings: how much is handed on to an agent, and how
much work a hostile sheet can demand before that decision is even reached.
"""

from typing import Final


XLSX_MAX_CELLS: Final[int] = 200_000
XLSX_MAX_SCANNED_CELLS: Final[int] = 5_000_000
