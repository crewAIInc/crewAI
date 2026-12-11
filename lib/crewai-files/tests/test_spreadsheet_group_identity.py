from crewai_files.spreadsheets import answers
from crewai_files.spreadsheets.answers import Query
from crewai_files.spreadsheets.reading import parse
import pytest


def ask(data: bytes, **kwargs) -> str:
    return answers.query(parse(data, "data.csv"), "data.csv", Query(**kwargs))


@pytest.mark.parametrize("operation", ["value_counts", "group_by"])
def test_different_decimals_remain_separate_groups(operation):
    kwargs = {"columns": ["key"]} if operation == "value_counts" else {"by": ["key"]}
    result = ask(b"key,amount\n1.231,1\n1.234,1\n", operation=operation, **kwargs)

    assert "1.231 | 1" in result
    assert "1.234 | 1" in result
    assert (
        "2 distinct" in result if operation == "value_counts" else "2 groups" in result
    )


@pytest.mark.parametrize("operation", ["value_counts", "group_by"])
def test_literal_empty_label_is_distinct_from_missing_value(operation):
    kwargs = {"columns": ["key"]} if operation == "value_counts" else {"by": ["key"]}
    result = ask(b"key,amount\n(empty),1\n,2\n", operation=operation, **kwargs)

    assert '"(empty)" | 1' in result
    assert "\n(empty) | 1" in result


def test_distinct_aggregation_counts_original_values():
    result = ask(
        b"key,amount\na,1.231\na,1.234\n",
        operation="group_by",
        by=["key"],
        aggregations=[{"fn": "count_distinct", "column": "amount"}],
    )

    assert "a | 2" in result


def test_multiple_group_keys_keep_missing_values_and_numeric_precision():
    result = ask(
        b"key,region,amount\n1.231,,4\n1.234,,7\n",
        operation="group_by",
        by=["key", "region"],
        aggregations=[{"fn": "sum", "column": "amount"}],
    )

    assert "1.231 | (empty) | 4" in result
    assert "1.234 | (empty) | 7" in result
