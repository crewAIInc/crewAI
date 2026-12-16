from unittest.mock import patch

from crewai_tools import ScrapeElementFromWebsiteTool, ScrapeWebsiteTool
import pytest
from requests import HTTPError, Response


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


@pytest.mark.parametrize("status", [404, 500])
def test_scrape_website_raises_for_http_error(status: int) -> None:
    page = make_page(status)
    with (
        patch(WEBSITE_GET, return_value=page),
        pytest.raises(HTTPError, match=str(status)),
    ):
        ScrapeWebsiteTool().run(website_url=page.url)


@pytest.mark.parametrize("status", [404, 500])
def test_scrape_element_raises_for_http_error(status: int) -> None:
    page = make_page(status)
    with (
        patch(ELEMENT_GET, return_value=page),
        pytest.raises(HTTPError, match=str(status)),
    ):
        ScrapeElementFromWebsiteTool().run(website_url=page.url, css_element="main")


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
