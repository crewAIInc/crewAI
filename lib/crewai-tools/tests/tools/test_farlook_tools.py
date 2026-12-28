from collections.abc import Iterator
import json
from unittest.mock import Mock, patch

from crewai.tools import ToolFailure
from pydantic import SecretStr
import pytest
import requests

from crewai_tools import FarlookExtractTool, FarlookSearchTool


@pytest.fixture
def post(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    monkeypatch.setenv("FARLOOK_API_KEY", "test-key")
    with patch("crewai_tools.tools.farlook_tools.requests.post") as request:
        request.return_value.status_code = 200
        yield request


def test_search_returns_only_results_and_uses_explicit_key(post: Mock) -> None:
    hit = {"title": "Example", "url": "https://example.com/", "content": "An excerpt"}
    post.return_value.content = json.dumps(
        {"results": [{**hit, "score": 1.0}], "usage": {"credits": 2}}
    ).encode()
    tool = FarlookSearchTool(api_key=SecretStr("explicit-key"))

    result = tool.to_structured_tool().invoke({"query": " example ", "max_results": 10})

    assert json.loads(result) == [hit]
    assert post.call_args.args == ("https://farlook.dev/v1/search",)
    assert post.call_args.kwargs["json"] == {"query": "example", "max_results": 10}
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer explicit-key"}


def test_search_preserves_empty_results(post: Mock) -> None:
    post.return_value.content = b'{"results": []}'
    assert json.loads(FarlookSearchTool().run(query="example")) == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": " "},
        {"query": "example", "max_results": 11},
        {"query": "example", "max_results": 0},
    ],
)
def test_search_rejects_invalid_arguments_before_http(
    post: Mock, arguments: dict[str, str | int]
) -> None:
    with pytest.raises(ValueError, match="arguments validation failed"):
        FarlookSearchTool().run(**arguments)
    post.assert_not_called()


def test_extract_requests_markdown_and_returns_page_content(post: Mock) -> None:
    post.return_value.content = b'{"data":[{"content":{"markdown":"# Example"}}]}'
    url = "https://example.com/page"

    assert FarlookExtractTool().run(url=url) == "# Example"
    assert post.call_args.args == ("https://farlook.dev/v1/extract",)
    assert post.call_args.kwargs["json"] == {"url": url, "formats": ["markdown"]}
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer test-key"}


@pytest.mark.parametrize("url", ["file:///tmp/example", "https://user:dummy@example.com/"])
def test_extract_rejects_invalid_urls_before_http(post: Mock, url: str) -> None:
    with pytest.raises(ValueError, match="arguments validation failed") as error:
        FarlookExtractTool().run(url=url)
    assert url not in str(error.value)
    post.assert_not_called()


def test_extract_reports_rejected_url(post: Mock) -> None:
    post.return_value.status_code = 400
    result = FarlookExtractTool().run(url="https://example.com/")
    assert isinstance(result, ToolFailure)
    assert result.message == "Farlook extract returned HTTP 400."


def test_extract_reports_no_page(post: Mock) -> None:
    post.return_value.content = b'{"data": []}'
    result = FarlookExtractTool().run(url="https://example.com/")
    assert isinstance(result, ToolFailure)
    assert result.message == "Farlook found no content for that URL."


def test_search_reports_timeout(post: Mock) -> None:
    post.side_effect = requests.Timeout
    result = FarlookSearchTool().run(query="example")
    assert isinstance(result, ToolFailure)
    assert result.message == "Farlook search timed out."


def test_search_reports_invalid_response(post: Mock) -> None:
    post.return_value.content = b'{"results": null}'
    result = FarlookSearchTool().run(query="example")
    assert isinstance(result, ToolFailure)
    assert result.message == "Farlook search returned an invalid response."


def test_search_reports_missing_api_key(
    post: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FARLOOK_API_KEY")
    result = FarlookSearchTool().run(query="example")
    assert isinstance(result, ToolFailure)
    assert "FARLOOK_API_KEY" in result.message
    post.assert_not_called()
