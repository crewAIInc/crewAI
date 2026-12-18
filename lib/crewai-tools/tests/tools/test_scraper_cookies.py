from unittest.mock import MagicMock, patch

import pytest

from crewai_tools.tools.scrape_element_from_website.scrape_element_from_website import (
    ScrapeElementFromWebsiteTool,
)
from crewai_tools.tools.scrape_website_tool.scrape_website_tool import (
    ScrapeWebsiteTool,
)


pytest.importorskip("bs4")

COOKIE = {"name": "session", "value": "TEST_SCRAPER_COOKIE"}
PAGE = "<html><body><p class='member'>Members only</p></body></html>"


@pytest.fixture(autouse=True)
def cookie_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_SCRAPER_COOKIE", "synthetic-session")


def _page() -> MagicMock:
    return MagicMock(text=PAGE, content=PAGE.encode(), apparent_encoding="utf-8")


@pytest.mark.parametrize(
    ("tool_cls", "module", "run_kwargs"),
    [
        (
            ScrapeWebsiteTool,
            "crewai_tools.tools.scrape_website_tool.scrape_website_tool",
            {},
        ),
        (
            ScrapeElementFromWebsiteTool,
            "crewai_tools.tools.scrape_element_from_website.scrape_element_from_website",
            {"css_element": ".member"},
        ),
    ],
)
def test_configured_cookies_are_sent_when_the_url_is_given_at_run_time(
    tool_cls: type, module: str, run_kwargs: dict[str, str]
) -> None:
    tool = tool_cls(cookies=COOKIE)

    with patch(f"{module}.safe_get", return_value=_page()) as safe_get:
        tool.run(website_url="https://example.com/article", **run_kwargs)

    assert safe_get.call_args.kwargs["cookies"] == {"session": "synthetic-session"}


def test_no_cookies_are_sent_when_none_are_configured() -> None:
    tool = ScrapeWebsiteTool()

    with patch(
        "crewai_tools.tools.scrape_website_tool.scrape_website_tool.safe_get",
        return_value=_page(),
    ) as safe_get:
        tool.run(website_url="https://example.com/article")

    assert safe_get.call_args.kwargs["cookies"] == {}
