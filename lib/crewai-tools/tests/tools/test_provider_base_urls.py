"""Tools that call Serper, Brave, Serply and Tavily can be pointed at another host."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from crewai_tools.tools.brave_search_tool.base import BraveSearchToolBase
from crewai_tools.tools.brave_search_tool.brave_image_tool import BraveImageSearchTool
from crewai_tools.tools.brave_search_tool.brave_llm_context_tool import (
    BraveLLMContextTool,
)
from crewai_tools.tools.brave_search_tool.brave_local_pois_tool import (
    BraveLocalPOIsDescriptionTool,
    BraveLocalPOIsTool,
)
from crewai_tools.tools.brave_search_tool.brave_news_tool import BraveNewsSearchTool
from crewai_tools.tools.brave_search_tool.brave_search_tool import BraveSearchTool
from crewai_tools.tools.brave_search_tool.brave_video_tool import BraveVideoSearchTool
from crewai_tools.tools.brave_search_tool.brave_web_tool import BraveWebSearchTool
from crewai_tools.tools.serper_dev_tool.serper_dev_tool import SerperDevTool
from crewai_tools.tools.serper_scrape_website_tool.serper_scrape_website_tool import (
    SerperScrapeWebsiteTool,
)
from crewai_tools.tools.serply_api_tool.serply_job_search_tool import (
    SerplyJobSearchTool,
)
from crewai_tools.tools.serply_api_tool.serply_news_search_tool import (
    SerplyNewsSearchTool,
)
from crewai_tools.tools.serply_api_tool.serply_scholar_search_tool import (
    SerplyScholarSearchTool,
)
from crewai_tools.tools.serply_api_tool.serply_web_search_tool import (
    SerplyWebSearchTool,
)
from crewai_tools.tools.serply_api_tool.serply_webpage_to_markdown_tool import (
    SerplyWebpageToMarkdownTool,
)
from crewai_tools.tools.tavily_extractor_tool import tavily_extractor_tool
from crewai_tools.tools.tavily_get_research_tool import tavily_get_research_tool
from crewai_tools.tools.tavily_research_tool import tavily_research_tool
from crewai_tools.tools.tavily_search_tool import tavily_search_tool
from crewai_tools.utilities.api_url import api_url, base_url_override


PROXY = "http://127.0.0.1:15000/proxy/provider"

BASE_URL_ENV_VARS = (
    "SERPER_BASE_URL",
    "SERPER_SCRAPE_BASE_URL",
    "BRAVE_BASE_URL",
    "SERPLY_BASE_URL",
    "TAVILY_BASE_URL",
)


@pytest.fixture(autouse=True)
def provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in BASE_URL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SERPER_API_KEY", "serper-key")
    monkeypatch.setenv("BRAVE_API_KEY", "brave-key")
    monkeypatch.setenv("SERPLY_API_KEY", "serply-key")
    monkeypatch.setenv("TAVILY_API_KEY", "tavily-key")


class TestApiUrl:
    def test_uses_the_default_when_the_variable_is_unset(self) -> None:
        assert api_url("SERPER_BASE_URL", "https://google.serper.dev", "/search") == (
            "https://google.serper.dev/search"
        )

    def test_uses_the_default_when_the_variable_is_empty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SERPER_BASE_URL", "")

        assert api_url("SERPER_BASE_URL", "https://google.serper.dev") == (
            "https://google.serper.dev"
        )

    def test_keeps_the_path_of_the_configured_base_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SERPER_BASE_URL", f"{PROXY}/")

        assert api_url("SERPER_BASE_URL", "https://google.serper.dev", "/news") == (
            f"{PROXY}/news"
        )

    def test_trims_surrounding_whitespace_from_the_configured_base_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SERPER_BASE_URL", f"  {PROXY}/  ")

        assert api_url("SERPER_BASE_URL", "https://google.serper.dev", "/news") == (
            f"{PROXY}/news"
        )
        assert base_url_override("SERPER_BASE_URL") == PROXY

    def test_whitespace_only_variable_counts_as_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SERPER_BASE_URL", "   ")

        assert api_url("SERPER_BASE_URL", "https://google.serper.dev", "/search") == (
            "https://google.serper.dev/search"
        )
        assert base_url_override("SERPER_BASE_URL") is None


def _ok_response(body: dict[str, Any]) -> MagicMock:
    response = MagicMock(status_code=200)
    response.json.return_value = body
    return response


class TestSerper:
    def test_search_goes_to_the_serper_host_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        post = MagicMock(return_value=_ok_response({"organic": []}))
        monkeypatch.setattr("requests.post", post)

        SerperDevTool().run(search_query="crewai")

        assert post.call_args.args[0] == "https://google.serper.dev/search"

    def test_search_goes_to_serper_base_url_with_the_api_key_header(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SERPER_BASE_URL", PROXY)
        post = MagicMock(return_value=_ok_response({"organic": []}))
        monkeypatch.setattr("requests.post", post)

        SerperDevTool(search_type="news").run(search_query="crewai")

        assert post.call_args.args[0] == f"{PROXY}/news"
        assert post.call_args.kwargs["headers"]["X-API-KEY"] == "serper-key"

    def test_an_explicit_base_url_wins_over_the_variable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SERPER_BASE_URL", PROXY)

        assert (
            SerperDevTool(base_url="https://serper.example").base_url
            == "https://serper.example"
        )

    def test_scrape_goes_to_the_scrape_host_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        post = MagicMock(return_value=_ok_response({"text": "page"}))
        monkeypatch.setattr(
            "crewai_tools.tools.serper_scrape_website_tool.serper_scrape_website_tool.validate_url",
            lambda url: url,
        )
        monkeypatch.setattr("requests.post", post)

        result = SerperScrapeWebsiteTool().run(url="https://example.com")

        assert result == "page"
        assert post.call_args.args[0] == "https://scrape.serper.dev/"

    def test_scrape_goes_to_serper_scrape_base_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SERPER_SCRAPE_BASE_URL", PROXY)
        post = MagicMock(return_value=_ok_response({"text": "page"}))
        monkeypatch.setattr(
            "crewai_tools.tools.serper_scrape_website_tool.serper_scrape_website_tool.validate_url",
            lambda url: url,
        )
        monkeypatch.setattr("requests.post", post)

        SerperScrapeWebsiteTool().run(url="https://example.com")

        assert post.call_args.args[0] == f"{PROXY}/"
        assert post.call_args.kwargs["headers"]["X-API-KEY"] == "serper-key"


BRAVE_TOOLS = [
    (BraveSearchTool, "/res/v1/web/search"),
    (BraveWebSearchTool, "/res/v1/web/search"),
    (BraveImageSearchTool, "/res/v1/images/search"),
    (BraveNewsSearchTool, "/res/v1/news/search"),
    (BraveVideoSearchTool, "/res/v1/videos/search"),
    (BraveLLMContextTool, "/res/v1/llm/context"),
    (BraveLocalPOIsTool, "/res/v1/local/pois"),
    (BraveLocalPOIsDescriptionTool, "/res/v1/local/descriptions"),
]


class TestBrave:
    @pytest.mark.parametrize(("tool_cls", "path"), BRAVE_TOOLS)
    def test_search_url_follows_brave_base_url(
        self, monkeypatch: pytest.MonkeyPatch, tool_cls: type, path: str
    ) -> None:
        monkeypatch.setenv("BRAVE_BASE_URL", PROXY)

        assert tool_cls().search_url == f"{PROXY}{path}"

    @pytest.mark.parametrize(("tool_cls", "path"), BRAVE_TOOLS)
    def test_search_url_defaults_to_the_brave_host(
        self, tool_cls: type, path: str
    ) -> None:
        assert tool_cls().search_url == f"https://api.search.brave.com{path}"

    def test_request_carries_the_subscription_token_to_brave_base_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAVE_BASE_URL", PROXY)
        get = MagicMock(return_value=_ok_response({"web": {"results": []}}))
        monkeypatch.setattr("requests.get", get)

        BraveWebSearchTool().run(q="crewai")

        assert get.call_args.args[0] == f"{PROXY}/res/v1/web/search"
        assert get.call_args.kwargs["headers"]["x-subscription-token"] == "brave-key"

    @pytest.mark.parametrize("tool_cls", [BraveSearchToolBase, BraveSearchTool])
    def test_declares_brave_base_url_as_optional(self, tool_cls: type) -> None:
        env_vars = {
            env_var.name: env_var
            for env_var in tool_cls.model_fields["env_vars"].default_factory()
        }

        assert env_vars["BRAVE_BASE_URL"].required is False


SERPLY_TOOLS = [
    (SerplyNewsSearchTool, "search_url", "/v1/news/"),
    (SerplyScholarSearchTool, "search_url", "/v1/scholar/"),
    (SerplyWebSearchTool, "search_url", "/v1/search/"),
    (SerplyJobSearchTool, "request_url", "/v1/job/search/"),
    (SerplyWebpageToMarkdownTool, "request_url", "/v1/request"),
]


class TestSerply:
    @pytest.mark.parametrize(("tool_cls", "field", "path"), SERPLY_TOOLS)
    def test_url_follows_serply_base_url(
        self, monkeypatch: pytest.MonkeyPatch, tool_cls: type, field: str, path: str
    ) -> None:
        monkeypatch.setenv("SERPLY_BASE_URL", PROXY)

        assert getattr(tool_cls.model_construct(), field) == f"{PROXY}{path}"

    @pytest.mark.parametrize(("tool_cls", "field", "path"), SERPLY_TOOLS)
    def test_url_defaults_to_the_serply_host(
        self, tool_cls: type, field: str, path: str
    ) -> None:
        assert getattr(tool_cls.model_construct(), field) == (
            f"https://api.serply.io{path}"
        )

    def test_search_carries_the_api_key_to_serply_base_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SERPLY_BASE_URL", PROXY)
        request = MagicMock(return_value=_ok_response({"results": []}))
        monkeypatch.setattr("requests.request", request)

        SerplyWebSearchTool().run(search_query="crewai")

        assert request.call_args.args[1].startswith(f"{PROXY}/v1/search/")
        assert request.call_args.kwargs["headers"]["X-API-KEY"] == "serply-key"

    @pytest.mark.parametrize(("tool_cls", "field", "path"), SERPLY_TOOLS)
    def test_declares_serply_base_url_as_optional(
        self, tool_cls: type, field: str, path: str
    ) -> None:
        env_vars = {
            env_var.name: env_var
            for env_var in tool_cls.model_fields["env_vars"].default_factory()
        }

        assert env_vars["SERPLY_BASE_URL"].required is False


TAVILY_MODULES = [
    (tavily_search_tool, "TavilySearchTool"),
    (tavily_extractor_tool, "TavilyExtractorTool"),
    (tavily_research_tool, "TavilyResearchTool"),
    (tavily_get_research_tool, "TavilyGetResearchTool"),
]


class TestTavily:
    @pytest.fixture
    def clients(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
        sync_client, async_client = MagicMock(), MagicMock()
        for module, _ in TAVILY_MODULES:
            monkeypatch.setattr(module, "TAVILY_AVAILABLE", True)
            monkeypatch.setattr(module, "TavilyClient", sync_client, raising=False)
            monkeypatch.setattr(
                module, "AsyncTavilyClient", async_client, raising=False
            )
        return {"sync": sync_client, "async": async_client}

    @pytest.mark.parametrize(("module", "tool_name"), TAVILY_MODULES)
    def test_clients_use_tavily_base_url(
        self,
        monkeypatch: pytest.MonkeyPatch,
        clients: dict[str, MagicMock],
        module: Any,
        tool_name: str,
    ) -> None:
        monkeypatch.setenv("TAVILY_BASE_URL", PROXY)

        getattr(module, tool_name)()

        assert clients["sync"].call_args.kwargs["api_base_url"] == PROXY
        assert clients["async"].call_args.kwargs["api_base_url"] == PROXY

    @pytest.mark.parametrize(("module", "tool_name"), TAVILY_MODULES)
    def test_clients_drop_a_trailing_slash_from_tavily_base_url(
        self,
        monkeypatch: pytest.MonkeyPatch,
        clients: dict[str, MagicMock],
        module: Any,
        tool_name: str,
    ) -> None:
        monkeypatch.setenv("TAVILY_BASE_URL", PROXY + "/")

        getattr(module, tool_name)()

        assert clients["sync"].call_args.kwargs["api_base_url"] == PROXY
        assert clients["async"].call_args.kwargs["api_base_url"] == PROXY

    @pytest.mark.parametrize(("module", "tool_name"), TAVILY_MODULES)
    def test_clients_keep_the_sdk_default_without_tavily_base_url(
        self, clients: dict[str, MagicMock], module: Any, tool_name: str
    ) -> None:
        getattr(module, tool_name)()

        assert clients["sync"].call_args.kwargs["api_base_url"] is None
        assert clients["async"].call_args.kwargs["api_base_url"] is None

    @pytest.mark.parametrize(("module", "tool_name"), TAVILY_MODULES)
    def test_declares_tavily_base_url_as_optional(
        self, module: Any, tool_name: str
    ) -> None:
        tool_cls = getattr(module, tool_name)
        env_vars = {
            env_var.name: env_var
            for env_var in tool_cls.model_fields["env_vars"].default_factory()
        }

        assert env_vars["TAVILY_BASE_URL"].required is False
