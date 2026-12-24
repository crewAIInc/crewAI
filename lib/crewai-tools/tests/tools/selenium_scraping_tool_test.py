import os
import socket
import tempfile
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from bs4 import BeautifulSoup
from crewai_tools.tools.selenium_scraping_tool.selenium_scraping_tool import (
    SeleniumScrapingTool,
)
from selenium.webdriver.chrome.options import Options


@pytest.fixture(autouse=True)
def public_example_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve example.com to a public IP so URL validation is deterministic.

    Mirrors the fixture in tests/rag/conftest.py: validate_url resolves DNS,
    and the real example.com answer depends on the host resolver.
    """
    original_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(
        host: str, port: int, *args: Any, **kwargs: Any
    ) -> list[tuple[Any, ...]]:
        if host == "example.com":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("93.184.216.34", port),
                )
            ]
        return original_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


def mock_driver_with_html(html_content):
    driver = MagicMock(current_url="https://example.com")
    mock_element = MagicMock()
    mock_element.get_attribute.return_value = html_content
    bs = BeautifulSoup(html_content, "html.parser")
    mock_element.text = bs.get_text()

    driver.find_elements.return_value = [mock_element]
    driver.find_element.return_value = mock_element

    return driver


def initialize_tool_with(mock_driver):
    tool = SeleniumScrapingTool(driver=mock_driver)
    return tool


@patch("selenium.webdriver.Chrome")
def test_tool_initialization(mocked_chrome):
    temp_dir = tempfile.mkdtemp()
    mocked_chrome.return_value = MagicMock()

    tool = SeleniumScrapingTool()

    assert tool.website_url is None
    assert tool.css_element is None
    assert tool.cookie is None
    assert tool.wait_time == 3
    assert tool.return_html is False

    try:
        os.rmdir(temp_dir)
    except:
        pass


@patch("selenium.webdriver.Chrome")
def test_tool_initialization_with_options(mocked_chrome):
    mocked_chrome.return_value = MagicMock()

    options = Options()
    options.add_argument("--disable-gpu")

    SeleniumScrapingTool(options=options)

    mocked_chrome.assert_called_once_with(options=options)


@patch("selenium.webdriver.Chrome")
def test_scrape_without_css_selector(_mocked_chrome_driver):
    html_content = "<html><body><div>test content</div></body></html>"
    mock_driver = mock_driver_with_html(html_content)
    tool = initialize_tool_with(mock_driver)

    result = tool._run(website_url="https://example.com")

    assert "test content" in result
    mock_driver.get.assert_called_once_with("https://example.com")
    mock_driver.find_element.assert_called_with("tag name", "body")
    mock_driver.close.assert_not_called()
    mock_driver.quit.assert_not_called()


@patch("selenium.webdriver.Chrome")
def test_scrape_with_css_selector(_mocked_chrome_driver):
    html_content = "<html><body><div>test content</div><div class='test'>test content in a specific div</div></body></html>"
    mock_driver = mock_driver_with_html(html_content)
    tool = initialize_tool_with(mock_driver)

    result = tool._run(website_url="https://example.com", css_element="div.test")

    assert "test content in a specific div" in result
    mock_driver.get.assert_called_once_with("https://example.com")
    mock_driver.find_elements.assert_called_with("css selector", "div.test")
    mock_driver.close.assert_not_called()
    mock_driver.quit.assert_not_called()


@patch("selenium.webdriver.Chrome")
def test_scrape_with_return_html_true(_mocked_chrome_driver):
    html_content = "<html><body><div>HTML content</div></body></html>"
    mock_driver = mock_driver_with_html(html_content)
    tool = initialize_tool_with(mock_driver)

    result = tool._run(website_url="https://example.com", return_html=True)

    assert html_content in result
    mock_driver.get.assert_called_once_with("https://example.com")
    mock_driver.find_element.assert_called_with("tag name", "body")
    mock_driver.close.assert_not_called()
    mock_driver.quit.assert_not_called()


@patch("selenium.webdriver.Chrome")
def test_scrape_with_return_html_false(_mocked_chrome_driver):
    html_content = "<html><body><div>HTML content</div></body></html>"
    mock_driver = mock_driver_with_html(html_content)
    tool = initialize_tool_with(mock_driver)

    result = tool._run(website_url="https://example.com", return_html=False)

    assert "HTML content" in result
    mock_driver.get.assert_called_once_with("https://example.com")
    mock_driver.find_element.assert_called_with("tag name", "body")
    mock_driver.close.assert_not_called()
    mock_driver.quit.assert_not_called()


@patch("selenium.webdriver.Chrome")
def test_scrape_with_driver_error(_mocked_chrome_driver):
    mock_driver = MagicMock()
    mock_driver.find_element.side_effect = Exception("WebDriver error occurred")
    tool = initialize_tool_with(mock_driver)
    result = tool._run(website_url="https://example.com")
    assert result == "Error scraping website: WebDriver error occurred"
    mock_driver.close.assert_not_called()
    mock_driver.quit.assert_not_called()


@patch("selenium.webdriver.Chrome")
def test_initialization_with_driver(_mocked_chrome_driver):
    mock_driver = MagicMock()
    tool = initialize_tool_with(mock_driver)
    assert tool.driver == mock_driver


class FakeWindowDriver:
    """Mimics a real chromedriver: closing the only window ends navigation."""

    def __init__(self) -> None:
        self.get_calls = 0
        self.window_closed = False
        self.quit_calls = 0

    def get(self, url: str) -> None:
        if self.window_closed:
            raise Exception("no such window: target window already closed")
        self.get_calls += 1
        self.current_url = url

    def find_element(self, by: str, selector: str):
        if self.window_closed:
            raise Exception("no such window: target window already closed")

        class Element:
            text = "body content"

            def get_attribute(self, name: str) -> str:
                return "<html><body>body content</body></html>"

        return Element()

    def find_elements(self, by: str, selector: str):
        if self.window_closed:
            raise Exception("no such window: target window already closed")
        return [self.find_element(by, selector)]

    def close(self) -> None:
        self.window_closed = True

    def quit(self) -> None:
        self.quit_calls += 1


@patch("selenium.webdriver.Chrome")
def test_driver_stays_reusable_across_runs(_mocked_chrome_driver):
    """The driver must survive a run so the tool can be called again.

    Real chromedriver raises 'no such window' once the only window has been
    closed, so closing the driver after every run made every call after the
    first fail.
    """
    driver = FakeWindowDriver()
    tool = SeleniumScrapingTool(driver=driver, wait_time=0)

    first = tool._run(website_url="https://example.com")
    second = tool._run(website_url="https://example.com", css_element="div.test")

    assert "body content" in first
    assert "body content" in second
    assert driver.get_calls == 2
    assert not driver.window_closed


@patch("selenium.webdriver.Chrome")
def test_close_ends_the_session(_mocked_chrome_driver):
    """close() must end the session so the browser process does not linger."""
    driver = FakeWindowDriver()
    tool = SeleniumScrapingTool(driver=driver, wait_time=0)

    tool.close()

    assert driver.quit_calls == 1


PRIVATE_URLS = [
    "http://127.0.0.1/admin",
    "http://localhost/admin",
    "http://10.0.0.5/internal",
    "http://169.254.169.254/latest/meta-data/",
    "http://[::1]/admin",
]


class BrowsingDriver:
    """Lands where the page sends it: redirected by ``get`` straight away, then
    moved again by the page itself while the tool waits."""

    def __init__(self, redirect: str | None = None, refresh: str | None = None):
        self.redirect = redirect
        self.refresh = refresh
        self.current_url = "data:,"
        self.visited: list[str] = []

    def get(self, url: str) -> None:
        self.visited.append(url)
        self.current_url = self.redirect or url

    def wait(self, _seconds: float) -> None:
        self.current_url = self.refresh or self.current_url

    def find_element(self, by: str, selector: str) -> MagicMock:
        element = MagicMock(text=f"content of {self.current_url}")
        element.get_attribute.return_value = f"<body>{self.current_url}</body>"
        return element

    def find_elements(self, by: str, selector: str) -> list[MagicMock]:
        return [self.find_element(by, selector)]


def scrape(driver: BrowsingDriver, url: str = "https://example.com", **kwargs: Any):
    tool = SeleniumScrapingTool(driver=driver)
    with patch(f"{SeleniumScrapingTool.__module__}.time.sleep", driver.wait):
        return tool._run(website_url=url, **kwargs)


@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_a_private_address_is_never_opened(url):
    driver = BrowsingDriver()

    result = scrape(driver, url)

    assert "private/reserved IP" in result
    assert driver.visited == []


def test_a_private_address_set_by_the_developer_is_never_opened():
    driver = BrowsingDriver()

    result = SeleniumScrapingTool(
        website_url="http://127.0.0.1/admin", driver=driver
    )._run()

    assert "private/reserved IP" in result
    assert driver.visited == []


@pytest.mark.parametrize("read", [{}, {"css_element": "div"}, {"return_html": True}])
@pytest.mark.parametrize("move", ["redirect", "refresh"])
@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_a_private_page_the_browser_was_sent_to_is_not_returned(url, move, read):
    result = scrape(BrowsingDriver(**{move: url}), **read)

    assert result.startswith("Error scraping website:")
    assert "private/reserved IP" in result
    assert "content of" not in result
    assert "<body>" not in result


def test_a_page_that_is_not_http_is_not_returned():
    result = scrape(BrowsingDriver(redirect="file:///etc/passwd"))

    assert "file:// URLs are not allowed" in result
    assert "content of" not in result


@pytest.mark.parametrize("move", ["redirect", "refresh"])
def test_a_public_page_the_browser_was_sent_to_is_returned(move):
    landed = "https://example.com/landing"

    assert scrape(BrowsingDriver(**{move: landed})) == f"content of {landed}"


def test_an_internal_host_can_be_allowed_by_name(monkeypatch):
    monkeypatch.setenv("CREWAI_TOOLS_ALLOWED_PRIVATE_HOSTS", "localhost")
    url = "http://localhost/app"

    assert scrape(BrowsingDriver(), url) == f"content of {url}"
