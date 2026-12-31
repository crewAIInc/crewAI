import os
from unittest.mock import MagicMock, patch

from crewai_tools.tools.serpwiz_tool.serpwiz_search_tool import SerpWizSearchTool
import pytest


@pytest.fixture(autouse=True)
def mock_serpwiz_api_key():
    with patch.dict(os.environ, {"SERPWIZ_API_KEY": "test_key"}):
        yield


def _page(results, next_page=None, **extra):
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "search_term": "test query",
        "results": results,
        "next_page": next_page,
        **extra,
    }
    return response


def _result(position):
    return {
        "position": position,
        "rank": position,
        "url": f"https://test{position}.com",
        "title": f"Test Title {position}",
        "description": f"Test Description {position}",
    }


def test_serpwiz_tool_initialization():
    tool = SerpWizSearchTool()
    assert tool.n_results == 10
    assert tool.country == ""
    assert tool.locale == ""
    assert tool.base_url == "https://api.serpwiz.com"


@patch("requests.get")
def test_serpwiz_tool_search(mock_get):
    mock_get.return_value = _page(
        [_result(1), {**_result(2), "date": "Dec 1, 2026"}, _result(3)],
        next_page=2,
        knowledge_panel={"name": "Test", "label": "Thing"},
        related_keywords={"keywords": [{"position": 1, "keyword": "related one"}]},
    )
    tool = SerpWizSearchTool(n_results=2, country="us", locale="en")

    result = tool.run(search_query="test query")

    assert result["searchParameters"] == {"q": "test query", "gl": "us", "hl": "en"}
    assert result["organic"] == [
        {
            "title": "Test Title 1",
            "link": "https://test1.com",
            "snippet": "Test Description 1",
            "position": 1,
        },
        {
            "title": "Test Title 2",
            "link": "https://test2.com",
            "snippet": "Test Description 2",
            "position": 2,
            "date": "Dec 1, 2026",
        },
    ]
    assert result["knowledgePanel"] == {"name": "Test", "label": "Thing"}
    assert result["relatedSearches"] == ["related one"]

    assert mock_get.call_count == 1
    assert mock_get.call_args.args[0] == "https://api.serpwiz.com/v1/google/search"
    assert mock_get.call_args.kwargs["params"] == {
        "q": "test query",
        "page": 1,
        "gl": "us",
        "hl": "en",
    }
    assert mock_get.call_args.kwargs["headers"] == {"X-API-Key": "test_key"}


@patch("requests.get")
def test_serpwiz_tool_fetches_more_pages(mock_get):
    mock_get.side_effect = [
        _page([_result(i) for i in range(1, 11)], next_page=2),
        _page([_result(i) for i in range(11, 21)], next_page=3),
    ]
    tool = SerpWizSearchTool(n_results=15)

    result = tool.run(search_query="test query")

    assert len(result["organic"]) == 15
    assert result["organic"][-1]["position"] == 15
    assert [c.kwargs["params"]["page"] for c in mock_get.call_args_list] == [1, 2]


@patch("requests.get")
def test_serpwiz_tool_stops_without_next_page(mock_get):
    mock_get.return_value = _page([_result(1)], next_page=None)
    tool = SerpWizSearchTool(n_results=30)

    result = tool.run(search_query="test query")

    assert len(result["organic"]) == 1
    assert mock_get.call_count == 1


@patch("requests.get")
def test_serpwiz_tool_skips_malformed_results(mock_get):
    mock_get.return_value = _page([{"title": "no url"}, "bad", _result(1)])

    result = SerpWizSearchTool().run(search_query="test query")

    assert [r["link"] for r in result["organic"]] == ["https://test1.com"]


@patch("requests.get")
def test_serpwiz_tool_base_url_override(mock_get):
    mock_get.return_value = _page([])
    with patch.dict(os.environ, {"SERPWIZ_BASE_URL": "https://proxy.example.com/"}):
        tool = SerpWizSearchTool()

    tool.run(search_query="test")

    assert mock_get.call_args.args[0] == "https://proxy.example.com/v1/google/search"


@patch("requests.get")
def test_api_error_handling(mock_get):
    mock_get.side_effect = Exception("API Error")

    with pytest.raises(Exception) as exc_info:
        SerpWizSearchTool().run(search_query="test")
    assert "API Error" in str(exc_info.value)


if __name__ == "__main__":
    pytest.main([__file__])
