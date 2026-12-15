from types import SimpleNamespace
from unittest.mock import Mock

from crewai_tools.tools.scrape_website_tool import scrape_website_tool as module
import pytest
import requests


URL = "https://example.com/docs/page?old=1"
PREFIX = "The following text is scraped website content:\n\n"


@pytest.fixture
def fetch(monkeypatch: pytest.MonkeyPatch) -> Mock:
    response = SimpleNamespace(
        text="<p>Hello world</p>", apparent_encoding="utf-8", url=URL
    )
    mock = Mock(return_value=response)
    monkeypatch.setattr(module, "safe_get", mock)
    return mock


def test_legacy_output_and_request_contract(
    fetch: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCRAPE_COOKIE", "cookie-value")
    fetch.return_value.text = (
        '<p> Hello\t world </p>\n<a href="/next">Next <b>page</b></a>'
    )
    tool = module.ScrapeWebsiteTool(
        website_url=URL, cookies={"name": "session", "value": "SCRAPE_COOKIE"}
    )
    assert (
        tool._run()
        == "The following text is scraped website content:\nHello world\nNext page"
    )
    fetch.assert_called_once_with(
        URL, timeout=15, headers=tool.headers, cookies={"session": "cookie-value"}
    )
    assert fetch.return_value.encoding == "utf-8"


@pytest.mark.parametrize(
    "headers",
    [
        None,
        {},
        {"User-Agent": "custom", "Referer": "https://custom.example"},
        {"user-agent": "custom", "referer": "custom"},
    ],
)
def test_custom_headers(fetch: Mock, headers: dict[str, str] | None) -> None:
    tool = module.ScrapeWebsiteTool(headers=headers)
    tool._run(website_url=URL)
    assert fetch.call_args.kwargs["headers"] == headers
    assert fetch.call_args.kwargs["headers"] is tool.headers


def test_independent_header_defaults() -> None:
    first, second = module.ScrapeWebsiteTool(), module.ScrapeWebsiteTool()
    first.headers["X-Test"] = "value"
    assert "X-Test" not in second.headers


def test_errors(fetch: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Website URL must be provided"):
        module.ScrapeWebsiteTool()._run()
    fetch.assert_not_called()
    fetch.side_effect = requests.RequestException("failed")
    with pytest.raises(requests.RequestException, match="failed"):
        module.ScrapeWebsiteTool()._run(website_url=URL)
    monkeypatch.setattr(module, "BEAUTIFULSOUP_AVAILABLE", False)
    with pytest.raises(ImportError, match="beautifulsoup4 is not installed"):
        module.ScrapeWebsiteTool()


def test_default_headers() -> None:
    headers = module.ScrapeWebsiteTool().headers
    assert headers == {
        "User-Agent": "CrewAI-ScrapeWebsiteTool",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.9",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }
    assert not any(key.lower() == "referer" for key in headers)


@pytest.mark.parametrize(
    ("href", "destination"),
    [
        ("https://external.example/a", "https://external.example/a"),
        ("http://external.example/a", "http://external.example/a"),
        ("https://example.com/a%7Cb", "https://example.com/a%7Cb"),
        ("https://example.com/a%60b", "https://example.com/a%60b"),
        ("https://[2001:db8::1]/a", "https://[2001:db8::1]/a"),
        ("/contact", "https://example.com/contact"),
        ("../contact", "https://example.com/contact"),
        ("contact", "https://example.com/docs/contact"),
        ("//external.example/path", "https://external.example/path"),
        ("?q=1&b=2", "https://example.com/docs/page?q=1&amp;b=2"),
        ("#section", "https://example.com/docs/page?old=1#section"),
        (
            "/café/%20?q=(a)&b=2#part",
            "https://example.com/café/%20?q=\\(a\\)&amp;b=2#part",
        ),
    ],
)
def test_links(fetch: Mock, href: str, destination: str) -> None:
    fetch.return_value.text = (
        f'<p>Read <a href="{href}"><strong>the</strong> <span>page</span></a> now</p>'
    )
    result = module.ScrapeWebsiteTool(include_links=True)._run(website_url=URL)
    assert result == PREFIX + f"Read [the page]({destination}) now"
    fetch.assert_called_once()


@pytest.mark.parametrize(
    "href",
    [
        "",
        " ",
        "javascript:alert(1)",
        "data:text/html,hi",
        "file:///tmp/file",
        "mailto:a@example.com",
        "tel:123",
        "https://[broken",
        "https://",
        "https://example.com:bad/a",
        "https://example.com:99999/a",
        "https://user:pass@example.com/x",
        "https://user@example.com/x",
        "https://:pass@example.com/x",
        "https://@example.com/x",
        "https://:@example.com/x",
        "//user:pass@example.com/x",
        "https://example.com/a|b",
        "https://example.com/a`b",
        "https://exa mple.com/a",
        "/a b",
        "/a\nb",
        "/a\tb",
        "/a\\b",
        "/a<b>",
        "/a\x7fb",
        "/a\x80b",
        "/a%zz",
        "//",
        "///ambiguous",
        "/a&quot;b",
    ],
)
def test_rejected_links_keep_text(fetch: Mock, href: str) -> None:
    fetch.return_value.text = f'<a href="{href}">Label</a>'
    assert (
        module.ScrapeWebsiteTool(include_links=True)._run(website_url=URL)
        == PREFIX + "Label"
    )


@pytest.mark.parametrize(
    "html",
    [
        "<p>Hello world</p>",
        "<a>Label</a>",
        '<a href="/a"></a>',
        '<a href="/a"><img alt="Not invented" src="image.png"></a>',
        '<p> Hello\t world </p>\n<a href="/next">Next <b>page</b></a>',
    ],
)
def test_legacy_option(fetch: Mock, html: str) -> None:
    fetch.return_value.text = html
    legacy = module.ScrapeWebsiteTool()._run(website_url=URL)
    assert module.ScrapeWebsiteTool(include_links=False)._run(website_url=URL) == legacy
    if "Next" not in html:
        assert (
            module.ScrapeWebsiteTool(include_links=True)._run(website_url=URL) == legacy
        )


@pytest.mark.parametrize(
    "response_url", ["https://redirect.example/final/page", None, "", Mock()]
)
def test_response_url_and_ignored_html_base(
    fetch: Mock, response_url: str | None | Mock
) -> None:
    fetch.return_value.url = response_url
    fetch.return_value.text = (
        '<base href="https://base.example/"><a href="next">Next</a>'
    )
    expected = (
        "https://redirect.example/final/next"
        if isinstance(response_url, str) and response_url
        else "https://example.com/docs/next"
    )
    assert (
        module.ScrapeWebsiteTool(include_links=True)._run(website_url=URL)
        == PREFIX + f"[Next]({expected})"
    )


def test_adjacent_and_duplicate_links(fetch: Mock) -> None:
    fetch.return_value.text = 'Before<a href="/a">A</a><a href="/a">A</a>after'
    assert (
        module.ScrapeWebsiteTool(include_links=True)._run(website_url=URL)
        == PREFIX + "Before [A](https://example.com/a) [A](https://example.com/a) after"
    )


def test_markdown_label_escaping(fetch: Mock) -> None:
    fetch.return_value.text = (
        '<a href="/a(b)">[café] \\ *bold* `code` &amp; (more) ! &amp;copy;</a>'
    )
    assert (
        module.ScrapeWebsiteTool(include_links=True)._run(website_url=URL)
        == PREFIX
        + r"[\[café\] \\ \*bold\* \`code\` &amp; \(more\) \! &amp;copy;](https://example.com/a\(b\))"
    )


@pytest.mark.parametrize("fixed", [False, True])
def test_configuration_and_input_schema(fetch: Mock, fixed: bool) -> None:
    tool = module.ScrapeWebsiteTool(
        website_url=URL if fixed else None, include_links=True
    )
    assert tool.model_dump(mode="json")["include_links"] is True
    assert set(tool.args_schema.model_fields) == (set() if fixed else {"website_url"})
    assert module.ScrapeWebsiteTool().include_links is False
    assert tool.run(**({} if fixed else {"website_url": URL})) == PREFIX + "Hello world"


def test_private_url_still_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREWAI_TOOLS_ALLOWED_PRIVATE_HOSTS", raising=False)
    monkeypatch.delenv("CREWAI_TOOLS_ALLOW_UNSAFE_PATHS", raising=False)
    with pytest.raises(ValueError, match="private/reserved IP"):
        module.ScrapeWebsiteTool(include_links=True)._run(
            website_url="http://127.0.0.1/admin"
        )


def test_rendered_markdown_preserves_label_and_destination(fetch: Mock) -> None:
    markdown_it = pytest.importorskip("markdown_it")
    from bs4 import BeautifulSoup

    fetch.return_value.text = '<a href="/a(b)%20?q=1&amp;amp;copy;=2#part">[café] \\ *bold* `code` &amp;copy;</a>'
    output = module.ScrapeWebsiteTool(include_links=True)._run(website_url=URL)
    rendered = BeautifulSoup(markdown_it.MarkdownIt().render(output), "html.parser")
    links = rendered.find_all("a")
    assert len(links) == 1
    assert links[0]["href"] == "https://example.com/a(b)%20?q=1&amp;copy;=2#part"
    assert links[0].get_text() == r"[café] \ *bold* `code` &copy;"
    assert not links[0].find_all(["em", "code"])
    fetch.assert_called_once()
