from unittest.mock import Mock, patch

import pytest
import requests

from crewai_tools.tools.scrape_element_from_website.scrape_element_from_website import (
    ScrapeElementFromWebsiteTool,
)
from crewai_tools.tools.scrape_website_tool.scrape_website_tool import (
    ScrapeWebsiteTool,
)


def _response(text: str, status_code: int = 200) -> Mock:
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


@patch("crewai_tools.security.safe_requests._raw_get")
@patch(
    "crewai_tools.tools.scrape_website_tool.scrape_website_tool.BeautifulSoup"
)
def test_scrape_website_tool_raises_on_http_error(
    mock_bs: Mock, mock_get: Mock
) -> None:
    mock_get.return_value = _response(
        "<html><body>404 Not Found</body></html>", status_code=404
    )

    tool = ScrapeWebsiteTool()

    with pytest.raises(requests.HTTPError):
        tool.run(website_url="https://example.com/missing")

    mock_bs.assert_not_called()


@patch("crewai_tools.security.safe_requests._raw_get")
@patch(
    "crewai_tools.tools.scrape_website_tool.scrape_website_tool.BeautifulSoup"
)
def test_scrape_website_tool_returns_page_content_on_success(
    mock_bs: Mock, mock_get: Mock
) -> None:
    mock_get.return_value = _response("<html><body>Hello</body></html>")
    mock_bs.return_value.get_text.return_value = "Hello"

    result = ScrapeWebsiteTool().run(website_url="https://example.com")

    assert result == "The following text is scraped website content:\n\nHello"
    mock_get.return_value.raise_for_status.assert_called_once_with()


@patch("crewai_tools.security.safe_requests._raw_get")
@patch(
    "crewai_tools.tools.scrape_element_from_website.scrape_element_from_website.BeautifulSoup"
)
def test_scrape_element_tool_raises_on_http_error(
    mock_bs: Mock, mock_get: Mock
) -> None:
    mock_get.return_value = _response(
        "<html><body>500 Server Error</body></html>", status_code=500
    )

    tool = ScrapeElementFromWebsiteTool()

    with pytest.raises(requests.HTTPError):
        tool.run(website_url="https://example.com/broken", css_element="h1")

    mock_bs.assert_not_called()


@patch("crewai_tools.security.safe_requests._raw_get")
@patch(
    "crewai_tools.tools.scrape_element_from_website.scrape_element_from_website.BeautifulSoup"
)
def test_scrape_element_tool_returns_selected_elements(
    mock_bs: Mock, mock_get: Mock
) -> None:
    mock_get.return_value = _response("<html><body><h1>Title</h1></body></html>")
    mock_bs.return_value.select.return_value = [
        Mock(get_text=Mock(return_value="Title"))
    ]

    result = ScrapeElementFromWebsiteTool().run(
        website_url="https://example.com", css_element="h1"
    )

    assert result == "Title"
    mock_get.return_value.raise_for_status.assert_called_once_with()
