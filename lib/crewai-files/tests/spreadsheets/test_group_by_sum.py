"""A grouped sum over a group with no numeric value.

pandas adds up an empty group to zero unless ``min_count`` keeps it blank, so an
unknown total read as a real zero and sorted among real ones.
"""

from __future__ import annotations

from crewai_files.spreadsheets import answers
from crewai_files.spreadsheets.answers import FRAMING, Query
from crewai_files.spreadsheets.reading import parse


def ask(book, name: str, **kwargs) -> str:
    return answers.query(book, name, Query(**kwargs))


def body(result: str) -> list[str]:
    """The result's lines without the framing line, a blank cell's padding cut."""
    first, _, rest = result.partition("\n")
    assert first == FRAMING
    return [line.rstrip() for line in rest.splitlines()]


def test_a_group_with_no_numeric_value_has_no_sum():
    book = parse(
        b"Group,Amount\nunknown,\nunknown,\nzero,0\nknown,12\nknown,-2\n",
        "amounts.csv",
    )

    result = ask(
        book,
        "amounts.csv",
        operation="group_by",
        by=["Group"],
        aggregations=[
            {"fn": "sum", "column": "Amount"},
            {"fn": "mean", "column": "Amount"},
        ],
    )

    assert body(result) == [
        "data: 5 rows in 3 groups by Group, sorted by sum Amount desc; groups 1-3:",
        "Group | sum Amount | mean Amount",
        "known | 10 | 5",
        "zero | 0 | 0",
        "unknown |  |",
    ]


def test_a_real_zero_and_values_that_cancel_are_still_totals():
    book = parse(b"k,v\nzero,0\ncancels,5\ncancels,-5\n", "c.csv")

    result = ask(
        book,
        "c.csv",
        operation="group_by",
        by=["k"],
        aggregations=[{"fn": "sum", "column": "v"}],
    )

    assert body(result)[1:] == ["k | sum v", "cancels | 0", "zero | 0"]


def test_a_group_of_only_text_has_no_sum_and_still_says_what_it_left_out():
    book = parse(b"k,v\na,x\na,y\nb,3\n", "t.csv")

    result = ask(
        book,
        "t.csv",
        operation="group_by",
        by=["k"],
        aggregations=[{"fn": "sum", "column": "v"}],
    )

    assert body(result) == [
        "data: 3 rows in 2 groups by k, sorted by sum v desc; groups 1-2:",
        "k | sum v",
        "b | 3",
        "a |",
        "(sum v leaves out 2 non-numeric cells.)",
    ]


def test_a_total_with_nothing_to_add_is_blank_without_by():
    book = parse(b"k,v\na,x\n", "n.csv")

    result = ask(
        book,
        "n.csv",
        operation="group_by",
        aggregations=[{"fn": "sum", "column": "v"}],
    )

    assert body(result)[-2:] == [
        "all rows |",
        "(sum v leaves out 1 non-numeric cell.)",
    ]
