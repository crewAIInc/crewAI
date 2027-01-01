from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.brave_search_tool.base import BraveSearchToolBase
from crewai_tools.tools.brave_search_tool.schemas import (
    WebSearchHeaders,
    WebSearchParams,
)
from crewai_tools.utilities.api_url import api_url


class BraveWebSearchTool(BraveSearchToolBase):
    """A tool that performs web searches using the Brave Search API."""

    name: str = "Brave Web Search"
    args_schema: type[BaseModel] = WebSearchParams
    header_schema: type[BaseModel] = WebSearchHeaders

    description: str = (
        "A tool that performs web searches using the Brave Search API. "
        "Results are returned as structured JSON data."
    )

    search_url: str = Field(
        default_factory=lambda: api_url(
            "BRAVE_BASE_URL", "https://api.search.brave.com", "/res/v1/web/search"
        )
    )

    def _refine_request_payload(self, params: dict[str, Any]) -> dict[str, Any]:
        return params

    def _refine_response(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        # Explicit JSON nulls are not missing keys, so `or` rather than a
        # .get() default: {"web": null} must read as no results, not crash.
        results = (response.get("web") or {}).get("results") or []
        refined = []
        for result in results:
            snippets = result.get("extra_snippets") or []
            if not snippets:
                desc = result.get("description")
                if desc:
                    snippets = [desc]
            refined.append(
                {
                    "url": result.get("url"),
                    "title": result.get("title"),
                    "snippets": snippets,
                }
            )
        return refined
