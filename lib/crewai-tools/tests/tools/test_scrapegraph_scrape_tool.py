from unittest.mock import MagicMock

import pytest


pytest.importorskip("scrapegraph_py")

from crewai_tools.tools.scrapegraph_scrape_tool.scrapegraph_scrape_tool import (  # noqa: E402
    ScrapegraphScrapeTool,
)


def _tool(**kwargs: str) -> ScrapegraphScrapeTool:
    tool = ScrapegraphScrapeTool(api_key="sgai-00000000-0000-0000-0000-000000000000", **kwargs)
    tool._client = MagicMock()
    return tool


def _sent_prompt(tool: ScrapegraphScrapeTool) -> str:
    return tool._client.smartscraper.call_args.kwargs["user_prompt"]


def test_run_uses_the_prompt_configured_at_construction():
    tool = _tool(user_prompt="Extract product prices")

    tool.run(website_url="https://example.com/article")

    assert _sent_prompt(tool) == "Extract product prices"


def test_a_run_time_prompt_overrides_the_configured_one():
    tool = _tool(user_prompt="Extract product prices")

    tool.run(website_url="https://example.com/article", user_prompt="List authors")

    assert _sent_prompt(tool) == "List authors"


def test_the_generic_prompt_is_used_when_none_is_given():
    tool = _tool()

    tool.run(website_url="https://example.com/article")

    assert _sent_prompt(tool) == "Extract the main content of the webpage"


def test_fixed_url_tool_uses_the_configured_prompt():
    tool = _tool(
        website_url="https://example.com/article", user_prompt="Extract product prices"
    )

    tool.run()

    assert _sent_prompt(tool) == "Extract product prices"
