from unittest.mock import Mock, patch

from crewai_tools.tools.scrape_element_from_website.scrape_element_from_website import (
    ScrapeElementFromWebsiteTool,
)
from crewai_tools.tools.scrape_website_tool.scrape_website_tool import (
    ScrapeWebsiteTool,
)
import pytest
import requests


_SCRAPE_WEBSITE_SAFE_GET = (
    "crewai_tools.tools.scrape_website_tool.scrape_website_tool.safe_get"
)
_SCRAPE_ELEMENT_SAFE_GET = (
    "crewai_tools.tools.scrape_element_from_website."
    "scrape_element_from_website.safe_get"
)


def _response(text: str, status_code: int = 200) -> Mock:
    """An HTTP response whose text is ``text``, raising like requests on 4xx/5xx."""
    response = Mock()
    response.text = text
    response.content = text.encode()
    response.apparent_encoding = "utf-8"
    response.status_code = status_code
    response.headers = {"content-type": "text/html"}
    if status_code >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(
            f"{status_code} Client Error"
        )
    else:
        response.raise_for_status.return_value = None
    return response


@patch(_SCRAPE_WEBSITE_SAFE_GET)
def test_scrape_website_tool_raises_on_http_error(mock_get: Mock) -> None:
    mock_get.return_value = _response(
        "<html><body>404 Not Found</body></html>", status_code=404
    )

    with pytest.raises(requests.HTTPError):
        ScrapeWebsiteTool().run(website_url="https://example.com/missing")


@patch(_SCRAPE_WEBSITE_SAFE_GET)
def test_scrape_website_tool_returns_page_content_on_success(mock_get: Mock) -> None:
    mock_get.return_value = _response("<html><body>Hello</body></html>")

    result = ScrapeWebsiteTool().run(website_url="https://example.com")

    assert result == "The following text is scraped website content:\n\nHello"


@patch(_SCRAPE_ELEMENT_SAFE_GET)
def test_scrape_element_tool_raises_on_http_error(mock_get: Mock) -> None:
    mock_get.return_value = _response(
        "<html><body>500 Server Error</body></html>", status_code=500
    )

    with pytest.raises(requests.HTTPError):
        ScrapeElementFromWebsiteTool().run(
            website_url="https://example.com/broken", css_element="h1"
        )


@patch(_SCRAPE_ELEMENT_SAFE_GET)
def test_scrape_element_tool_returns_selected_elements(mock_get: Mock) -> None:
    mock_get.return_value = _response("<html><body><h1>Title</h1></body></html>")

    result = ScrapeElementFromWebsiteTool().run(
        website_url="https://example.com", css_element="h1"
    )

    assert result == "Title"
