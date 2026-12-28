from typing import Any
from unittest.mock import MagicMock, patch

from crewai_tools.tools.scrape_element_from_website.scrape_element_from_website import (
    ScrapeElementFromWebsiteTool,
)
from crewai_tools.tools.scrape_website_tool.scrape_website_tool import (
    ScrapeWebsiteTool,
)
import pytest


pytest.importorskip("bs4")

COOKIE = {"name": "session", "value": "TEST_SCRAPER_COOKIE"}
SENT = {"session": "synthetic-session"}
PAGE = "<html><body><p class='member'>Members only</p></body></html>"


@pytest.fixture(autouse=True)
def cookie_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_SCRAPER_COOKIE", "synthetic-session")


@pytest.fixture(params=[ScrapeWebsiteTool, ScrapeElementFromWebsiteTool])
def tool_cls(request: pytest.FixtureRequest) -> Any:
    return request.param


def _cookies_sent(tool: Any, **run_kwargs: str) -> dict[str, str]:
    """Run the tool offline and return the cookies of its request."""
    if isinstance(tool, ScrapeElementFromWebsiteTool) and not tool.css_element:
        run_kwargs["css_element"] = ".member"
    page = MagicMock(text=PAGE, content=PAGE.encode(), apparent_encoding="utf-8")

    with patch(f"{type(tool).__module__}.safe_get", return_value=page) as safe_get:
        assert "Members only" in tool.run(**run_kwargs)

    cookies: dict[str, str] = safe_get.call_args.kwargs["cookies"]
    return cookies


def _fixed(tool_cls: Any, url: str, cookies: dict[str, str]) -> Any:
    if tool_cls is ScrapeElementFromWebsiteTool:
        return tool_cls(website_url=url, cookies=cookies, css_element=".member")
    return tool_cls(website_url=url, cookies=cookies)


@pytest.mark.parametrize("domain", ["example.com", ".example.com", "Example.com"])
@pytest.mark.parametrize("url", ["https://example.com/a", "https://app.example.com/a"])
def test_a_cookie_goes_to_its_own_domain(tool_cls: Any, url: str, domain: str) -> None:
    tool = tool_cls(cookies={**COOKIE, "domain": domain})

    assert _cookies_sent(tool, website_url=url) == SENT


@pytest.mark.parametrize(
    "url",
    [
        "https://attacker.test/",
        "https://notexample.com/",
        "https://example.com.attacker.test/",
        "https://attacker.test/?u=.example.com",
        "https://example.com@attacker.test/",
        # urlparse reads example.com here, but requests connects to attacker.test.
        "https://attacker.test\\@example.com/",
    ],
)
def test_a_cookie_does_not_go_to_another_domain(tool_cls: Any, url: str) -> None:
    tool = tool_cls(cookies={**COOKIE, "domain": "example.com"})

    assert _cookies_sent(tool, website_url=url) == {}


@pytest.mark.parametrize("cookie", [COOKIE, {**COOKIE, "domain": "."}])
def test_a_cookie_for_no_site_is_not_sent_and_the_page_is_still_read(
    tool_cls: Any, cookie: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    tool = tool_cls(cookies=cookie)

    assert _cookies_sent(tool, website_url="https://attacker.test/") == {}
    assert "Add a 'domain' to the cookie" in caplog.text


def test_a_cookie_goes_to_the_site_the_developer_fixed(tool_cls: Any) -> None:
    tool = _fixed(tool_cls, "https://example.com/article", COOKIE)

    assert _cookies_sent(tool) == SENT


def test_a_domain_limits_the_cookie_of_a_fixed_site_too(tool_cls: Any) -> None:
    cookie = {**COOKIE, "domain": "example.com"}
    tool = _fixed(tool_cls, "https://other.test/", cookie)

    assert _cookies_sent(tool) == {}


def test_no_cookies_are_sent_when_none_are_configured(
    tool_cls: Any, caplog: pytest.LogCaptureFixture
) -> None:
    assert _cookies_sent(tool_cls(), website_url="https://example.com/article") == {}
    assert "cookie" not in caplog.text
