from crewai_tools.tools.jina_scrape_website_tool.jina_scrape_website_tool import (
    JinaScrapeWebsiteTool,
)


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
