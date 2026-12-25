import csv

from crewai_files.spreadsheets.reading import SpreadsheetError, parse
import pytest


@pytest.mark.parametrize("extension", ["csv", "tsv"])
def test_reads_long_fields_within_the_file_size_limit(extension):
    previous_limit = csv.field_size_limit(131072)
    try:
        value = "x" * 131073
        workbook = parse(f"notes\n{value}\n".encode(), f"notes.{extension}")

        assert workbook.sheets[0].grid == [["notes"], [value]]
    finally:
        csv.field_size_limit(previous_limit)


def test_file_size_limit_still_rejects_oversized_csv():
    with pytest.raises(SpreadsheetError) as error:
        parse(b"notes\n" + b"x" * 200, "notes.csv", max_bytes=100)
    assert error.value.reason == "too_large"


def test_short_file_does_not_lower_an_existing_csv_limit():
    previous_limit = csv.field_size_limit(1000000)
    try:
        parse(b"notes\nx\n", "notes.csv")
        assert csv.field_size_limit() == 1000000
    finally:
        csv.field_size_limit(previous_limit)
