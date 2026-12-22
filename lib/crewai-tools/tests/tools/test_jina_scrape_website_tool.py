from unittest.mock import MagicMock, patch

from crewai_tools.tools.jina_scrape_website_tool.jina_scrape_website_tool import (
    JinaScrapeWebsiteTool,
)


MODULE = "crewai_tools.tools.jina_scrape_website_tool.jina_scrape_website_tool"


def test_constructor_does_not_mutate_the_caller_custom_headers():
    custom_headers = {"X-Custom": "1"}

    tool = JinaScrapeWebsiteTool(api_key="secret", custom_headers=custom_headers)

    assert custom_headers == {"X-Custom": "1"}
    assert tool.headers == {"X-Custom": "1", "Authorization": "Bearer secret"}
    assert tool.headers is not custom_headers


def test_constructor_records_the_api_key_it_received():
    tool = JinaScrapeWebsiteTool(api_key="secret")

    assert tool.api_key == "secret"
    assert tool.headers == {"Authorization": "Bearer secret"}


def test_run_uses_the_url_configured_at_construction():
    tool = JinaScrapeWebsiteTool(website_url="https://example.com")
    response = MagicMock(text="# Example")

    with (
        patch(f"{MODULE}.validate_url", side_effect=lambda url: url),
        patch(f"{MODULE}.requests.get", return_value=response) as get,
    ):
        result = tool.run()

    assert result == "# Example"
    assert get.call_args.args[0] == "https://r.jina.ai/https://example.com"


def test_run_still_requires_a_url_when_none_is_configured():
    tool = JinaScrapeWebsiteTool()

    assert "website_url" in tool.args_schema.model_fields
