"""Tests for the Querit search tool."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests

from crewai_tools.tools.querit_search_tool import QueritSearchTool

POST = "crewai_tools.tools.querit_search_tool.querit_search_tool.requests.post"


@pytest.fixture(autouse=True)
def querit_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUERIT_API_KEY", "test-api-key")


def _mock_response(json_data: Any) -> MagicMock:
    response = MagicMock()
    response.json.return_value = json_data
    response.raise_for_status.return_value = None
    response.text = ""
    return response


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUERIT_API_KEY", raising=False)
    with pytest.raises(ValueError, match="QUERIT_API_KEY"):
        QueritSearchTool()


def test_posts_default_payload_and_returns_response() -> None:
    data = {"results": {"result": [{"url": "https://example.com"}]}}
    with patch(POST, return_value=_mock_response(data)) as post:
        result = QueritSearchTool().run(query="latest release notes")

    post.assert_called_once_with(
        "https://api.querit.ai/v1/search",
        headers={
            "Accept": "application/json",
            "Authorization": "Bearer test-api-key",
            "Content-Type": "application/json",
        },
        json={"query": "latest release notes", "count": 10},
        timeout=30,
    )
    assert result == data


def test_runtime_parameters_and_filters_are_mapped() -> None:
    with patch(POST, return_value=_mock_response({"results": {"result": []}})) as post:
        QueritSearchTool().run(
            query="release notes",
            count=5,
            site_include=["docs.example.com"],
            site_exclude=["old.example.com"],
            time_range="w1",
            country_include=["united states", "canada"],
            language_include=["english"],
        )

    assert post.call_args.kwargs["json"] == {
        "query": "release notes",
        "count": 5,
        "filters": {
            "sites": {
                "include": ["docs.example.com"],
                "exclude": ["old.example.com"],
            },
            "timeRange": {"date": "w1"},
            "geo": {"countries": {"include": ["united states", "canada"]}},
            "languages": {"include": ["english"]},
        },
    }


def test_constructor_defaults_are_used_without_runtime_overrides() -> None:
    tool = QueritSearchTool(count=4, site_include=["docs.example.com"])
    with patch(POST, return_value=_mock_response({})) as post:
        tool.run(query="release notes")

    assert post.call_args.kwargs["json"] == {
        "query": "release notes",
        "count": 4,
        "filters": {"sites": {"include": ["docs.example.com"]}},
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"time_range": "last week"},
        {"count": 0},
        {"site_include": "docs.example.com"},
    ],
)
def test_invalid_runtime_arguments_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        QueritSearchTool().run(query="release notes", **kwargs)


def test_http_error_is_reported() -> None:
    response = _mock_response({})
    response.status_code = 401
    response.text = '{"error": "invalid key"}'
    response.raise_for_status.side_effect = requests.HTTPError("401", response=response)

    with patch(POST, return_value=response) as post:
        with pytest.raises(RuntimeError, match="status 401"):
            QueritSearchTool().run(query="release notes")
    post.assert_called_once()


def test_error_code_in_http_200_response_is_reported() -> None:
    response = _mock_response(
        {"error_code": 429, "error_msg": "Too many requests", "search_id": "example-id"}
    )
    with patch(POST, return_value=response) as post:
        with pytest.raises(RuntimeError) as exc_info:
            QueritSearchTool().run(query="release notes")
    post.assert_called_once()
    message = str(exc_info.value)
    assert "error code 429" in message
    assert "Too many requests" in message
    assert "search_id: example-id" in message


def test_schema_describes_accepted_filter_values() -> None:
    fields = QueritSearchTool().args_schema.model_fields
    assert "united states" in fields["country_include"].description
    assert "english" in fields["language_include"].description
