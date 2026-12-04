"""The delimiter sniffer keeps the last line of a complete sample."""

from crewai_files.spreadsheets.reading import parse


def test_the_last_line_of_a_complete_file_counts_when_sniffing() -> None:
    """The only line naming the delimiter is a row, not the cut of a sample."""
    book = parse(b"Report\n\nRegion;Amount\n", "a.csv")

    assert book.sheets[0].grid[-1] == ["Region", "Amount"]
