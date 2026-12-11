"""Live integration test for SearchApiDevTool against the real SearchApi API.

Only runs when a SEARCHAPI_API_KEY is present (e.g. in CI via a secret).
Skipped otherwise so the suite stays green with no credentials.
"""

import os

import pytest

from crewai_tools.tools.searchapi_dev_tool.searchapi_dev_tool import SearchApiDevTool

pytestmark = pytest.mark.skipif(
    "SEARCHAPI_API_KEY" not in os.environ,
    reason="SEARCHAPI_API_KEY not set; requires a live SearchApi account",
)


def test_live_google_search_returns_organic_results() -> None:
    tool = SearchApiDevTool(engine="google", n_results=3)
    result = tool.run(search_query="crewai")

    assert result["searchParameters"]["engine"] == "google"
    assert "organic_results" in result
    assert isinstance(result["organic_results"], list)
    assert len(result["organic_results"]) <= 3


def test_live_google_news_engine() -> None:
    tool = SearchApiDevTool(engine="google_news", n_results=2)
    result = tool.run(search_query="artificial intelligence")

    assert result["searchParameters"]["engine"] == "google_news"
    assert "news_results" in result
