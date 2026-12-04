"""Regression tests for the scrape tools' ``cookies`` handling.

The ``cookies`` field is typed ``dict[str, str] | None`` — a plain
name-to-value mapping (e.g. ``{"session": "abc"}``). The tools must store it
verbatim so it is forwarded to ``safe_get`` unchanged, not try to interpret it
as a ``{"name": ..., "value": ...}`` record.
"""

from __future__ import annotations

from crewai_tools.tools.scrape_element_from_website.scrape_element_from_website import (
    ScrapeElementFromWebsiteTool,
)
from crewai_tools.tools.scrape_website_tool.scrape_website_tool import (
    ScrapeWebsiteTool,
)


def test_scrape_element_cookies_accepts_name_value_mapping() -> None:
    tool = ScrapeElementFromWebsiteTool(
        website_url="https://example.com",
        css_element="div",
        cookies={"session": "abc", "theme": "dark"},
    )

    assert tool.cookies == {"session": "abc", "theme": "dark"}


def test_scrape_website_cookies_accepts_name_value_mapping() -> None:
    tool = ScrapeWebsiteTool(
        website_url="https://example.com",
        cookies={"session": "abc", "theme": "dark"},
    )

    assert tool.cookies == {"session": "abc", "theme": "dark"}
