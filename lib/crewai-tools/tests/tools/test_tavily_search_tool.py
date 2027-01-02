"""Tests for TavilySearchTool numeric configuration validation."""

from __future__ import annotations

import json
import sys
import types
from typing import Any

import pytest
from pydantic import ValidationError


try:
    import tavily  # noqa: F401
except ImportError:
    _fake_tavily = types.ModuleType("tavily")

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

    _fake_tavily.TavilyClient = _FakeClient  # type: ignore[attr-defined]
    _fake_tavily.AsyncTavilyClient = _FakeClient  # type: ignore[attr-defined]
    sys.modules["tavily"] = _fake_tavily

from crewai_tools.tools.tavily_search_tool.tavily_search_tool import (  # noqa: E402
    TavilySearchTool,
)


class _FakeSearchClient:
    """Tavily client stub returning one long result."""

    def search(self, **kwargs: Any) -> dict[str, Any]:
        return {"results": [{"content": "x" * 100}]}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_content_length_per_result": -5},
        {"max_results": 0},
        {"max_results": -3},
        {"days": 0},
        {"days": -1},
        {"timeout": 0},
        {"timeout": -10},
    ],
)
def test_non_positive_numeric_config_is_rejected(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        TavilySearchTool(api_key="test", **kwargs)


def test_content_is_truncated_to_the_configured_cap() -> None:
    tool = TavilySearchTool(api_key="test", max_content_length_per_result=10)
    tool.client = _FakeSearchClient()

    result = json.loads(tool._run(query="crewai"))

    assert result["results"][0]["content"] == "x" * 10 + "..."


def test_zero_content_cap_truncates_content_away() -> None:
    tool = TavilySearchTool(api_key="test", max_content_length_per_result=0)
    tool.client = _FakeSearchClient()

    result = json.loads(tool._run(query="crewai"))

    assert result["results"][0]["content"] == "..."
