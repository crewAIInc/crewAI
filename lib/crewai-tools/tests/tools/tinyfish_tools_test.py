import json
import sys
from unittest.mock import MagicMock, patch

import pytest

from crewai_tools import (
    TinyFishAgentTool,
    TinyFishBrowserTool,
    TinyFishFetchTool,
    TinyFishSearchTool,
)


MODULE = "crewai_tools.tools.tinyfish_tools"


def response(status: int, body: dict) -> MagicMock:
    resp = MagicMock(status_code=status, text=json.dumps(body))
    resp.json.return_value = body
    return resp


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("TINYFISH_API_KEY", "test-key")


@pytest.mark.parametrize(
    ("tool", "kwargs"),
    [
        (TinyFishSearchTool, {"query": "q"}),
        (TinyFishFetchTool, {"urls": ["https://example.com"]}),
        (TinyFishAgentTool, {"url": "https://example.com", "goal": "g"}),
        (TinyFishBrowserTool, {"url": "https://example.com"}),
    ],
)
def test_missing_api_key_returns_error(monkeypatch, tool, kwargs):
    monkeypatch.delenv("TINYFISH_API_KEY", raising=False)
    assert "TINYFISH_API_KEY" in tool().run(**kwargs)


@patch(f"{MODULE}.tinyfish_search_tool.requests.get")
def test_search_sends_filters_as_documented(mock_get, api_key):
    mock_get.return_value = response(
        200,
        {
            "query": "agents",
            "results": [{"position": 1, "title": "A", "url": "https://a.dev", "snippet": "s"}],
            "total_results": 1,
            "page": 0,
        },
    )

    out = json.loads(
        TinyFishSearchTool().run(
            query="agents",
            domain_type="news",
            include_domains=["github.com", "arxiv.org"],
            exclude_domains=["pinterest.com"],
            recency_minutes=60,
        )
    )

    assert out["results"][0]["url"] == "https://a.dev"
    params = mock_get.call_args.kwargs["params"]
    assert params == {
        "query": "agents",
        "page": 0,
        "domain_type": "news",
        "recency_minutes": 60,
        "include_domains": "github.com,arxiv.org",
        "exclude_domains": "pinterest.com",
    }
    assert mock_get.call_args.kwargs["headers"]["X-API-Key"] == "test-key"


@patch(f"{MODULE}.tinyfish_search_tool.requests.get")
def test_search_rejects_recency_with_dates(mock_get, api_key):
    out = TinyFishSearchTool().run(query="q", recency_minutes=60, after_date="2026-01-01")
    assert out.startswith("Error")
    mock_get.assert_not_called()


@patch(f"{MODULE}.tinyfish_search_tool.requests.get")
def test_search_reports_api_errors(mock_get, api_key):
    mock_get.return_value = response(401, {"error": {"code": "INVALID_API_KEY"}})
    assert "401" in TinyFishSearchTool().run(query="q")


@patch(f"{MODULE}.tinyfish_fetch_tool.requests.post")
def test_fetch_returns_pages_and_errors(mock_post, api_key):
    mock_post.return_value = response(
        200,
        {
            "results": [
                {
                    "url": "https://a.dev",
                    "final_url": "https://a.dev/",
                    "title": "A",
                    "text": "x" * 50,
                    "description": "dropped",
                }
            ],
            "errors": [{"url": "https://b.invalid", "error": "invalid_url"}],
        },
    )

    out = json.loads(
        TinyFishFetchTool(max_content_chars=10).run(
            urls=["https://a.dev", "https://b.invalid"]
        )
    )

    assert out["results"] == [
        {"url": "https://a.dev", "final_url": "https://a.dev/", "title": "A", "text": "x" * 10}
    ]
    assert out["errors"][0]["error"] == "invalid_url"
    assert mock_post.call_args.kwargs["json"] == {
        "urls": ["https://a.dev", "https://b.invalid"],
        "format": "markdown",
    }


@patch(f"{MODULE}.tinyfish_agent_tool.requests.post")
def test_agent_builds_run_request(mock_post, api_key):
    mock_post.return_value = response(
        200,
        {
            "run_id": "run_1",
            "status": "COMPLETED",
            "result": {"price": 799},
            "error": None,
            "num_of_steps": 4,
            "started_at": "2026-01-01T00:00:00Z",
        },
    )
    tool = TinyFishAgentTool(
        browser_profile="stealth", proxy_country_code="de", profile_id="prof_1", max_steps=20
    )

    out = json.loads(tool.run(url="https://shop.example", goal="Get the price"))

    assert out == {
        "run_id": "run_1",
        "status": "COMPLETED",
        "result": {"price": 799},
        "error": None,
        "num_of_steps": 4,
    }
    assert mock_post.call_args.kwargs["json"] == {
        "url": "https://shop.example",
        "goal": "Get the price",
        "api_integration": "crewai",
        "browser_profile": "stealth",
        "proxy_config": {"enabled": True, "country_code": "DE"},
        "use_profile": True,
        "profile_id": "prof_1",
        "agent_config": {"max_steps": 20},
    }


@patch(f"{MODULE}.tinyfish_agent_tool.requests.post")
def test_agent_passes_failed_runs_through(mock_post, api_key):
    mock_post.return_value = response(
        200,
        {
            "run_id": "run_2",
            "status": "FAILED",
            "result": None,
            "error": {"message": "blocked", "category": "AGENT_FAILURE"},
            "num_of_steps": 3,
        },
    )
    out = json.loads(TinyFishAgentTool().run(url="https://x.example", goal="g"))
    assert out["status"] == "FAILED"
    assert out["error"]["category"] == "AGENT_FAILURE"


def test_browser_needs_playwright(api_key, monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    assert "Playwright" in TinyFishBrowserTool().run(url="https://example.com")


@patch(f"{MODULE}.tinyfish_browser_tool.requests.delete")
@patch(f"{MODULE}.tinyfish_browser_tool.requests.post")
def test_browser_closes_session_after_loading(mock_post, mock_delete, api_key, monkeypatch):
    pytest.importorskip("playwright.sync_api")
    mock_post.return_value = response(
        201,
        {
            "session_id": "tf-1",
            "cdp_url": "wss://host.example/tf-1",
            "base_url": "https://host.example/tf-1",
        },
    )
    page = MagicMock(url="https://example.com/")
    page.inner_text.return_value = "Example Domain"
    browser = MagicMock()
    browser.contexts = [MagicMock(pages=[page])]
    playwright = MagicMock()
    playwright.chromium.connect_over_cdp.return_value = browser
    manager = MagicMock()
    manager.__enter__.return_value = playwright
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: manager)

    out = TinyFishBrowserTool(proxy_country_code="de").run(url="https://example.com")

    assert out == "URL: https://example.com/\n\nExample Domain"
    playwright.chromium.connect_over_cdp.assert_called_once_with("wss://host.example/tf-1")
    assert mock_post.call_args.kwargs["json"] == {"proxy_config": {"country_code": "DE"}}
    assert mock_delete.call_args.args[0] == "https://api.browser.tinyfish.ai/tf-1"


@patch(f"{MODULE}.tinyfish_browser_tool.requests.delete")
@patch(f"{MODULE}.tinyfish_browser_tool.requests.post")
def test_browser_closes_session_when_page_fails(mock_post, mock_delete, api_key, monkeypatch):
    pytest.importorskip("playwright.sync_api")
    mock_post.return_value = response(
        201, {"session_id": "tf-2", "cdp_url": "wss://host.example/tf-2"}
    )
    playwright = MagicMock()
    playwright.chromium.connect_over_cdp.side_effect = RuntimeError("connect failed")
    manager = MagicMock()
    manager.__enter__.return_value = playwright
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: manager)

    out = TinyFishBrowserTool().run(url="https://example.com")

    assert "connect failed" in out
    assert mock_delete.call_args.args[0] == "https://api.browser.tinyfish.ai/tf-2"
