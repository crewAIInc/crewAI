import sys
import types

import pytest

from crewai_tools.tools.firecrawl_scrape_website_tool.firecrawl_scrape_website_tool import (
    FirecrawlScrapeWebsiteTool,
)

@pytest.mark.vcr()
def test_firecrawl_scrape_tool_integration():
    tool = FirecrawlScrapeWebsiteTool()
    result = tool.run(url="https://firecrawl.dev")

    assert result is not None
    assert hasattr(result, 'markdown')
    assert len(result.markdown) > 0
    assert "Firecrawl" in result.markdown or "firecrawl" in result.markdown.lower()


class _FakeFirecrawlApp:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key


@pytest.fixture
def fake_firecrawl(monkeypatch):
    module = types.ModuleType("firecrawl")
    module.FirecrawlApp = _FakeFirecrawlApp
    monkeypatch.setitem(sys.modules, "firecrawl", module)
    return module


def test_scrape_tool_stores_api_key(fake_firecrawl):
    tool = FirecrawlScrapeWebsiteTool(api_key="test-key")

    assert tool.api_key == "test-key"
    assert tool._firecrawl.api_key == "test-key"
