import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from crewai_tools.tools.spider_tool.spider_tool import SpiderTool


@pytest.fixture
def spider_client():
    client = MagicMock()
    client.scrape_url.return_value = "# Example"
    module = ModuleType("spider")
    module.Spider = MagicMock(return_value=client)  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"spider": module}):
        yield client


def test_run_uses_the_url_configured_at_construction(spider_client):
    tool = SpiderTool(api_key="test-key", website_url="https://example.com")

    result = tool.run()

    assert result == "# Example"
    assert spider_client.scrape_url.call_args.kwargs["url"] == "https://example.com"


def test_run_with_a_configured_url_still_accepts_a_mode(spider_client):
    spider_client.crawl_url.return_value = "# Crawled"
    tool = SpiderTool(api_key="test-key", website_url="https://example.com")

    result = tool.run(mode="crawl")

    assert result == "# Crawled"
    assert spider_client.crawl_url.call_args.kwargs["url"] == "https://example.com"


def test_run_still_requires_a_url_when_none_is_configured(spider_client):
    tool = SpiderTool(api_key="test-key")

    assert "website_url" in tool.args_schema.model_fields
