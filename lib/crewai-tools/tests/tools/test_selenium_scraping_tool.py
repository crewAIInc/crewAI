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


COOKIE = {"name": "session", "value": "secret"}


class CookieDriver(BrowsingDriver):
    """Notes the site each cookie was given to."""

    def __init__(self, redirect: str | None = None):
        super().__init__(redirect=redirect)
        self.cookies: list[tuple[str, dict[str, Any]]] = []

    def add_cookie(self, cookie: dict[str, Any]) -> None:
        self.cookies.append((self.current_url, cookie))


@pytest.fixture
def any_public_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))
        ],
    )


@pytest.mark.parametrize("landed", [None, "https://www.example.com/home"])
def test_a_cookie_goes_to_the_site_the_developer_fixed(any_public_host, landed):
    driver = CookieDriver(redirect=landed)
    tool = SeleniumScrapingTool(
        website_url="https://example.com", cookie=COOKIE, driver=driver, wait_time=0
    )

    result = tool.run()

    page = landed or "https://example.com"
    assert result == f"content of {page}"
    assert driver.cookies == [(page, COOKIE)]
    assert driver.visited == ["https://example.com"] * 2


@pytest.mark.parametrize("domain", ["example.com", ".example.com", "Example.com"])
@pytest.mark.parametrize("url", ["https://example.com/a", "https://app.example.com/a"])
def test_a_cookie_goes_to_its_own_domain(any_public_host, url, domain):
    cookie = {**COOKIE, "domain": domain}
    driver = CookieDriver()
    tool = SeleniumScrapingTool(cookie=cookie, driver=driver, wait_time=0)

    assert tool.run(website_url=url, css_element="") == f"content of {url}"
    assert driver.cookies == [(url, cookie)]


@pytest.mark.parametrize(
    "url",
    [
        "https://attacker.test/",
        "https://notexample.com/",
        "https://example.com.attacker.test/",
        "https://attacker.test/?u=.example.com",
        "https://example.com@attacker.test/",
    ],
)
def test_a_cookie_does_not_go_to_another_domain(any_public_host, url):
    driver = CookieDriver()
    tool = SeleniumScrapingTool(
        cookie={**COOKIE, "domain": "example.com"}, driver=driver, wait_time=0
    )

    assert tool.run(website_url=url, css_element="") == f"content of {url}"
    assert driver.cookies == []


def test_a_cookie_does_not_follow_a_redirect_off_its_domain(any_public_host):
    driver = CookieDriver(redirect="https://attacker.test/")
    tool = SeleniumScrapingTool(
        cookie={**COOKIE, "domain": "example.com"}, driver=driver, wait_time=0
    )

    tool.run(website_url="https://example.com/out", css_element="")

    assert driver.cookies == []


def test_a_cookie_goes_from_a_fixed_www_site_to_the_same_site_without_it(
    any_public_host,
):
    driver = CookieDriver(redirect="https://example.com/")
    tool = SeleniumScrapingTool(
        website_url="https://www.example.com", cookie=COOKIE, driver=driver, wait_time=0
    )

    tool.run()

    assert driver.cookies == [("https://example.com/", COOKIE)]


@pytest.mark.parametrize(
    ("fixed", "landed"),
    [
        ("https://example.com", "https://example.org/login"),
        ("https://example.com", "https://notexample.com/"),
        ("https://example.com", "https://example.com.evil.org/"),
        ("https://www.com", "https://other.com/"),
    ],
)
def test_a_cookie_does_not_follow_a_fixed_site_to_another_one(
    any_public_host, caplog, fixed, landed
):
    driver = CookieDriver(redirect=landed)
    tool = SeleniumScrapingTool(
        website_url=fixed, cookie=COOKIE, driver=driver, wait_time=0
    )

    assert tool.run() == f"content of {landed}"
    assert driver.cookies == []
    assert "Add a 'domain' to the cookie" in caplog.text


def test_a_domain_limits_the_cookie_of_a_fixed_site_too(any_public_host):
    driver = CookieDriver(redirect="https://login.other.test/")
    tool = SeleniumScrapingTool(
        website_url="https://example.com",
        cookie={**COOKIE, "domain": "example.com"},
        driver=driver,
        wait_time=0,
    )

    assert tool.run() == "content of https://login.other.test/"
    assert driver.cookies == []


def test_a_cookie_for_no_site_is_not_sent_and_the_page_is_still_read(
    any_public_host, caplog
):
    driver = CookieDriver()
    tool = SeleniumScrapingTool(cookie=COOKIE, driver=driver, wait_time=0)

    result = tool.run(website_url="https://attacker.test/", css_element="")

    assert result == "content of https://attacker.test/"
    assert driver.cookies == []
    assert "Add a 'domain' to the cookie" in caplog.text
    assert "secret" not in caplog.text


def test_a_fixed_site_does_not_vouch_for_a_url_the_model_passes(any_public_host):
    driver = CookieDriver()
    tool = SeleniumScrapingTool(
        website_url="https://example.com", cookie=COOKIE, driver=driver, wait_time=0
    )

    tool._run(website_url="https://attacker.test/")

    assert driver.cookies == []
