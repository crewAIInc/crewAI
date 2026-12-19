from unittest.mock import patch

from crewai.tools import ToolFailure
from crewai_tools import ScrapeElementFromWebsiteTool, ScrapeWebsiteTool
import pytest
from requests import Response


WEBSITE_GET = "crewai_tools.tools.scrape_website_tool.scrape_website_tool.safe_get"
ELEMENT_GET = "crewai_tools.tools.scrape_element_from_website.scrape_element_from_website.safe_get"


def make_page(status: int) -> Response:
    page = Response()
    page.url = "https://example.com/"
    page.status_code = status
    page._content = (
        b"<main>Article</main><footer>Credits</footer>"
        if status == 200
        else b"<main>Error page</main>"
    )
    return page


@pytest.mark.parametrize(
    ("status", "retryable"), [(404, False), (429, True), (500, False), (503, True)]
)
def test_scrape_website_reports_http_error(status: int, retryable: bool) -> None:
    page = make_page(status)
    with patch(WEBSITE_GET, return_value=page):
        result = ScrapeWebsiteTool().run(website_url=page.url)
    assert isinstance(result, ToolFailure)
    assert (result.code, result.retryable) == (str(status), retryable)
    assert "Error page" not in result.as_agent_message()


@pytest.mark.parametrize(
    ("status", "retryable"), [(404, False), (429, True), (500, False), (503, True)]
)
def test_scrape_element_reports_http_error(status: int, retryable: bool) -> None:
    page = make_page(status)
    with patch(ELEMENT_GET, return_value=page):
        result = ScrapeElementFromWebsiteTool().run(
            website_url=page.url, css_element="main"
        )
    assert isinstance(result, ToolFailure)
    assert (result.code, result.retryable) == (str(status), retryable)
    assert "Error page" not in result.as_agent_message()


def test_scrape_website_returns_whole_page() -> None:
    page = make_page(200)
    with patch(WEBSITE_GET, return_value=page):
        text = ScrapeWebsiteTool().run(website_url=page.url)
    assert "Article" in text
    assert "Credits" in text


def test_scrape_element_returns_only_selected_text() -> None:
    page = make_page(200)
    with patch(ELEMENT_GET, return_value=page):
        text = ScrapeElementFromWebsiteTool().run(
            website_url=page.url, css_element="main"
        )
    assert text == "Article"
