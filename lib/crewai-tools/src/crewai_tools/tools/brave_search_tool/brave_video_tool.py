from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.brave_search_tool.base import BraveSearchToolBase
from crewai_tools.tools.brave_search_tool.schemas import (
    VideoSearchHeaders,
    VideoSearchParams,
)
from crewai_tools.utilities.api_url import api_url


class BraveVideoSearchTool(BraveSearchToolBase):
    """A tool that performs video searches using the Brave Search API."""

    name: str = "Brave Video Search"
    args_schema: type[BaseModel] = VideoSearchParams
    header_schema: type[BaseModel] = VideoSearchHeaders

    description: str = (
        "A tool that performs video searches using the Brave Search API. "
        "Results are returned as structured JSON data."
    )

    search_url: str = Field(
        default_factory=lambda: api_url(
            "BRAVE_BASE_URL", "https://api.search.brave.com", "/res/v1/videos/search"
        )
    )

    def _refine_request_payload(self, params: dict[str, Any]) -> dict[str, Any]:
        return params

    def _refine_response(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        # {"results": null} is not a missing key; read it as no results.
        results = response.get("results") or []
        return [
            {
                "url": result.get("url"),
                "title": result.get("title"),
                "description": result.get("description"),
            }
            for result in results
        ]
