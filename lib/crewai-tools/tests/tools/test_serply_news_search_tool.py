from unittest.mock import MagicMock, patch

import pytest
import requests

from crewai_tools.tools.serply_api_tool.serply_news_search_tool import (
    SerplyNewsSearchTool,
)


MODULE = "crewai_tools.tools.serply_api_tool.serply_news_search_tool"
ENTRY = {
    "title": "Agent news",
    "link": "https://news.example.com/rss/123",
    "source": {"title": "Example News"},
    "published": "2026-12-01",
}


def _response(url: str, status_code: int = 200, **headers: str) -> requests.Response:
    response = requests.Response()
    response.url = url
    response.status_code = status_code
    response.headers.update(headers)
    return response


def _run_with_article(article: requests.Response) -> str:
    search = MagicMock()
    search.json.return_value = {"entries": [ENTRY]}
    with (
        patch(f"{MODULE}.requests.request", return_value=search),
        patch(f"{MODULE}.requests.get", return_value=article),
    ):
        return SerplyNewsSearchTool().run(search_query="agent news")


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERPLY_API_KEY", "test-key")


def test_article_without_redirect_uses_its_own_url() -> None:
    article = _response("https://news.example.com/rss/123")

    result = _run_with_article(article)

    assert "Link: https://news.example.com/rss/123" in result


def test_article_behind_a_relative_redirect_uses_the_final_absolute_url() -> None:
    article = _response("https://news.example.com/article")
    article.history = [
        _response("https://news.example.com/rss/123", 302, Location="/article")
    ]

    result = _run_with_article(article)

    assert "Link: https://news.example.com/article" in result


def test_article_behind_an_absolute_redirect_uses_the_final_url() -> None:
    article = _response("https://publisher.example.org/story")
    article.history = [
        _response(
            "https://news.example.com/rss/123",
            302,
            Location="https://publisher.example.org/story",
        )
    ]

    result = _run_with_article(article)

    assert "Link: https://publisher.example.org/story" in result
