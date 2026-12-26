"""Tools with their own __init__ still accept the standard BaseTool options."""

import sys
from types import ModuleType
from typing import Any

import pytest

from crewai_tools.tools.invoke_crewai_automation_tool.invoke_crewai_automation_tool import (
    InvokeCrewAIAutomationTool,
)
from crewai_tools.tools.linkup.linkup_search_tool import LinkupSearchTool
from crewai_tools.tools.scrapfly_scrape_website_tool.scrapfly_scrape_website_tool import (
    ScrapflyScrapeWebsiteTool,
)


class FakeClient:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


@pytest.fixture(autouse=True)
def fake_sdks(monkeypatch: pytest.MonkeyPatch) -> None:
    linkup = ModuleType("linkup")
    linkup.LinkupClient = FakeClient  # type: ignore[attr-defined]
    scrapfly = ModuleType("scrapfly")
    scrapfly.ScrapflyClient = FakeClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "linkup", linkup)
    monkeypatch.setitem(sys.modules, "scrapfly", scrapfly)


def make_linkup(**kwargs: Any) -> LinkupSearchTool:
    return LinkupSearchTool(api_key="test-key", **kwargs)


def make_scrapfly(**kwargs: Any) -> ScrapflyScrapeWebsiteTool:
    return ScrapflyScrapeWebsiteTool(api_key="test-key", **kwargs)


def make_invoke(**kwargs: Any) -> InvokeCrewAIAutomationTool:
    return InvokeCrewAIAutomationTool(
        crew_api_url="https://crew.example.com",
        crew_bearer_token="test-token",
        crew_name="Research crew",
        crew_description="Runs the research crew",
        **kwargs,
    )


FACTORIES = [
    pytest.param(make_linkup, id="linkup"),
    pytest.param(make_scrapfly, id="scrapfly"),
    pytest.param(make_invoke, id="invoke_crewai_automation"),
]


@pytest.mark.parametrize("make_tool", FACTORIES)
def test_accepts_base_tool_options(make_tool: Any) -> None:
    tool = make_tool(result_as_answer=True, max_usage_count=2)

    assert tool.result_as_answer is True
    assert tool.max_usage_count == 2


@pytest.mark.parametrize("make_tool", [FACTORIES[0], FACTORIES[1]])
def test_accepts_custom_name_and_description(make_tool: Any) -> None:
    tool = make_tool(name="Company news", description="Find recent company news")

    assert tool.name == "Company news"
    assert tool.description.endswith("Find recent company news")


def test_scrapfly_keeps_its_default_name_and_description() -> None:
    tool = make_scrapfly()

    assert tool.name == "Scrapfly web scraping API tool"
    assert "Scrape a webpage url using Scrapfly" in tool.description


def test_scrapfly_reads_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRAPFLY_API_KEY", "env-key")

    tool = ScrapflyScrapeWebsiteTool()

    assert tool.scrapfly.kwargs == {"key": "env-key"}


def test_scrapfly_explicit_api_key_wins_over_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SCRAPFLY_API_KEY", "env-key")

    tool = ScrapflyScrapeWebsiteTool(api_key="explicit-key")

    assert tool.scrapfly.kwargs == {"key": "explicit-key"}
