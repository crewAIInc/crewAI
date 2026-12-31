"""File output shared by the search tools."""

from contextlib import suppress
from datetime import datetime


def save_search_results(content: str, timestamp: datetime) -> str:
    """Keep the timestamped filename and suffix collisions without overwriting."""
    stem = f"search_results_{timestamp:%Y-%m-%d_%H-%M-%S}"
    filename = f"{stem}.txt"
    suffix = 0
    while True:
        # Exclusive creation also protects simultaneous writers.
        with suppress(FileExistsError):
            with open(filename, "x", encoding="utf-8") as file:
                file.write(content)
            return filename
        suffix += 1
        filename = f"{stem}_{suffix}.txt"
