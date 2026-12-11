import os
from unittest.mock import patch

import pytest
from crewai_tools.tools.searchapi_dev_tool.searchapi_dev_tool import SearchApiDevTool


class FakeResponse:
    """Minimal stand-in for a requests.Response."""

    def __init__(self, payload=None, status_code=200, text=""):
        self._payload = payload if payload is not None else {}
        self.status_code = status_code
        self.text = text

    def json(self):
        return self._payload


@pytest.fixture(autouse=True)
def mock_searchapi_api_key():
    with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "test_key"}):
        yield


@pytest.fixture
def searchapi_tool():
    return SearchApiDevTool(n_results=2)


def test_searchapi_tool_initialization():
    tool = SearchApiDevTool()
    assert tool.engine == "google"
    assert tool.n_results == 10
    assert tool.save_file is False
    assert tool.page == 0
    assert tool.country is None
    assert tool.location is None
    assert tool.locale is None


def test_searchapi_tool_custom_initialization():
    tool = SearchApiDevTool(
        engine="google_news",
        n_results=5,
        save_file=True,
        country="US",
        location="New York",
        locale="en",
        device="mobile",
    )
    assert tool.engine == "google_news"
    assert tool.n_results == 5
    assert tool.save_file is True
    assert tool.country == "US"
    assert tool.location == "New York"
    assert tool.locale == "en"
    assert tool.device == "mobile"


@patch("requests.get")
def test_searchapi_tool_google_search(mock_get, searchapi_tool):
    mock_get.return_value = FakeResponse(
        {
            "searchParameters": {"engine": "google", "q": "test query"},
            "organic_results": [
                {"title": "T1", "link": "http://e1.com", "snippet": "S1"},
                {"title": "T2", "link": "http://e2.com", "snippet": "S2"},
                {"title": "T3", "link": "http://e3.com", "snippet": "S3"},
            ],
            "knowledge_graph": {"title": "KG"},
        }
    )

    result = searchapi_tool.run(search_query="test query")

    assert result["searchParameters"]["engine"] == "google"
    assert result["searchParameters"]["q"] == "test query"
    # n_results=2 trims organic_results from 3 to 2
    assert len(result["organic_results"]) == 2
    assert result["organic_results"][0]["title"] == "T1"
    # non-primary blocks are preserved as-is
    assert result["knowledge_graph"]["title"] == "KG"


@patch("requests.get")
def test_searchapi_tool_google_news_engine(mock_get, searchapi_tool):
    tool = SearchApiDevTool(n_results=2, engine="google_news")
    mock_get.return_value = FakeResponse(
        {
            "searchParameters": {"engine": "google_news"},
            "news_results": [
                {"title": "N1", "link": "http://n1.com", "date": "2026-01-01"},
                {"title": "N2", "link": "http://n2.com"},
                {"title": "N3", "link": "http://n3.com"},
            ],
        }
    )

    result = tool.run(search_query="latest AI news")

    assert result["searchParameters"]["engine"] == "google_news"
    assert len(result["news_results"]) == 2
    assert result["news_results"][0]["title"] == "N1"


@patch("requests.get")
def test_searchapi_tool_engine_override_in_run(mock_get, searchapi_tool):
    mock_get.return_value = FakeResponse(
        {
            "searchParameters": {"engine": "google_jobs"},
            "jobs_results": [
                {"title": "Job 1", "link": "http://job1.com"},
                {"title": "Job 2", "link": "http://job2.com"},
            ],
        }
    )

    result = searchapi_tool.run(search_query="data engineer", engine="google_jobs")

    assert result["searchParameters"]["engine"] == "google_jobs"
    assert len(result["jobs_results"]) == 2


@patch("requests.get")
def test_searchapi_tool_sends_authorization_header(mock_get, searchapi_tool):
    mock_get.return_value = FakeResponse(
        {"searchParameters": {"engine": "google"}, "organic_results": []}
    )

    searchapi_tool.run(search_query="test")

    called = mock_get.call_args
    assert called.kwargs["headers"]["Authorization"] == "Bearer test_key"


@patch("requests.get")
def test_searchapi_tool_location_wins_over_country(mock_get):
    tool = SearchApiDevTool(country="US", location="New York")
    mock_get.return_value = FakeResponse({"organic_results": []})

    tool.run(search_query="test")

    params = mock_get.call_args.kwargs["params"]
    assert params["location"] == "New York"
    # location and gl are mutually exclusive on SearchApi; gl must be absent
    assert "gl" not in params


@patch("requests.get")
def test_searchapi_tool_sends_mobile_device_param(mock_get):
    tool = SearchApiDevTool(device="mobile")
    mock_get.return_value = FakeResponse({"organic_results": []})

    tool.run(search_query="test")

    params = mock_get.call_args.kwargs["params"]
    assert params["device"] == "mobile"


def test_invalid_engine_raises():
    tool = SearchApiDevTool()
    with pytest.raises(ValueError) as exc_info:
        tool.run(search_query="test", engine="invalid_engine")
    assert "Invalid engine" in str(exc_info.value)


def test_missing_api_key_raises():
    tool = SearchApiDevTool()
    with patch.dict(os.environ, {"SEARCHAPI_API_KEY": ""}):
        with pytest.raises(RuntimeError) as exc_info:
            tool.run(search_query="test")
    assert "SEARCHAPI_API_KEY" in str(exc_info.value)


@patch("requests.get")
def test_http_error_status_401(mock_get):
    tool = SearchApiDevTool()
    mock_get.return_value = FakeResponse(status_code=401, text="invalid key")

    with pytest.raises(RuntimeError) as exc_info:
        tool.run(search_query="test")
    message = str(exc_info.value)
    assert "401" in message
    assert "unauthorized" in message


@patch("requests.get")
def test_network_error_propagates(mock_get):
    import requests

    tool = SearchApiDevTool()
    mock_get.side_effect = requests.exceptions.ConnectionError("boom")

    with pytest.raises(requests.exceptions.ConnectionError):
        tool.run(search_query="test")


@patch("requests.get")
def test_request_security_properties(mock_get, searchapi_tool):
    mock_get.return_value = FakeResponse({"organic_results": []})

    searchapi_tool.run(search_query="test")

    called = mock_get.call_args
    # key travels in the Authorization header, never in the URL/query
    assert called.kwargs["headers"]["Authorization"] == "Bearer test_key"
    assert "api_key" not in called.kwargs["params"]
    url = called.args[0]  # base_url is passed positionally to requests.get
    assert "test_key" not in url
    assert url.startswith("https://")
    # never follow redirects (don't forward the Bearer token to another origin)
    assert called.kwargs.get("allow_redirects") is False


@patch("requests.get")
def test_api_key_override_sent_in_header(mock_get):
    tool = SearchApiDevTool(api_key="explicit_key")
    mock_get.return_value = FakeResponse({"organic_results": []})

    tool.run(search_query="test")

    called = mock_get.call_args
    assert called.kwargs["headers"]["Authorization"] == "Bearer explicit_key"


@patch("requests.get")
def test_page_not_sent_by_default(mock_get, searchapi_tool):
    mock_get.return_value = FakeResponse({"organic_results": []})

    searchapi_tool.run(search_query="test")

    params = mock_get.call_args.kwargs["params"]
    assert "page" not in params


@patch("requests.get")
def test_page_sent_when_paginating(mock_get):
    tool = SearchApiDevTool()
    mock_get.return_value = FakeResponse({"organic_results": []})

    tool.run(search_query="test", page=2)

    params = mock_get.call_args.kwargs["params"]
    assert params["page"] == 2


if __name__ == "__main__":
    pytest.main([__file__])
