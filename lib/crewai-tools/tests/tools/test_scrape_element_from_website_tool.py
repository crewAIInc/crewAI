from unittest.mock import MagicMock, patch

from crewai_tools.tools.scrape_element_from_website.scrape_element_from_website import (
    ScrapeElementFromWebsiteTool,
)


def _scrape(html: bytes, css_element: str) -> str:
    tool = ScrapeElementFromWebsiteTool()
    with patch(
        "crewai_tools.tools.scrape_element_from_website."
        "scrape_element_from_website.safe_get",
        return_value=MagicMock(content=html),
    ):
        return tool._run(website_url="https://example.com", css_element=css_element)


def test_list_items_are_not_glued_together() -> None:
    html = b"<ul><li>apple</li><li>banana</li></ul>"

    assert _scrape(html, "ul") == "apple\nbanana"


def test_table_cells_are_not_glued_together() -> None:
    html = b"<table><tr><td>Alice</td><td>30</td></tr></table>"

    assert _scrape(html, "tr") == "Alice\n30"


def test_multiple_matched_elements_stay_on_separate_lines() -> None:
    html = b"<p>first</p><p>second</p>"

    assert _scrape(html, "p") == "first\nsecond"
