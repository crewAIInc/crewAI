"""Regression tests for Tavily tools honoring an explicitly passed ``api_key``.

Both Tavily tools expose a ``TAVILY_API_KEY`` env var but never accepted an
``api_key`` constructor argument, silently ignoring it and always reading the
environment. Passing ``api_key="..."`` must reach the underlying Tavily client.
"""

from __future__ import annotations

from typing import Any

from crewai_tools.tools.tavily_get_research_tool.tavily_get_research_tool import (
    TavilyGetResearchTool,
)
from crewai_tools.tools.tavily_research_tool.tavily_research_tool import (
    TavilyResearchTool,
)
import pytest


class _FakeClient:
    """Stands in for TavilyClient / AsyncTavilyClient and records ctor kwargs."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


@pytest.mark.parametrize("env_key", [None, "environment-key"])
def test_get_research_tool_honors_explicit_api_key(
    monkeypatch: pytest.MonkeyPatch, env_key: str | None
) -> None:
    monkeypatch.setattr(
        "crewai_tools.tools.tavily_get_research_tool.tavily_get_research_tool.TavilyClient",
        _FakeClient,
    )
    monkeypatch.setattr(
        "crewai_tools.tools.tavily_get_research_tool.tavily_get_research_tool.AsyncTavilyClient",
        _FakeClient,
    )
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    if env_key is not None:
        monkeypatch.setenv("TAVILY_API_KEY", env_key)
    monkeypatch.setenv("TAVILY_BASE_URL", "https://tavily.example.com")

    tool = TavilyGetResearchTool(api_key="explicit-key")

    assert tool._client.kwargs["api_key"] == "explicit-key"
    assert tool._async_client.kwargs["api_key"] == "explicit-key"
    assert tool._client.kwargs["api_base_url"] == "https://tavily.example.com"
    assert tool._async_client.kwargs["api_base_url"] == "https://tavily.example.com"


@pytest.mark.parametrize("env_key", [None, "environment-key"])
def test_research_tool_honors_explicit_api_key(
    monkeypatch: pytest.MonkeyPatch, env_key: str | None
) -> None:
    monkeypatch.setattr(
        "crewai_tools.tools.tavily_research_tool.tavily_research_tool.TavilyClient",
        _FakeClient,
    )
    monkeypatch.setattr(
        "crewai_tools.tools.tavily_research_tool.tavily_research_tool.AsyncTavilyClient",
        _FakeClient,
    )
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    if env_key is not None:
        monkeypatch.setenv("TAVILY_API_KEY", env_key)
    monkeypatch.setenv("TAVILY_BASE_URL", "https://tavily.example.com")

    tool = TavilyResearchTool(api_key="explicit-key")

    assert tool._client.kwargs["api_key"] == "explicit-key"
    assert tool._async_client.kwargs["api_key"] == "explicit-key"
    assert tool._client.kwargs["api_base_url"] == "https://tavily.example.com"
    assert tool._async_client.kwargs["api_base_url"] == "https://tavily.example.com"
