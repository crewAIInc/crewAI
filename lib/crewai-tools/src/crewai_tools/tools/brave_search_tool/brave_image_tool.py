from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.brave_search_tool.base import BraveSearchToolBase
from crewai_tools.tools.brave_search_tool.schemas import (
    ImageSearchHeaders,
    ImageSearchParams,
)
from crewai_tools.utilities.api_url import api_url


class BraveImageSearchTool(BraveSearchToolBase):
    """A tool that performs image searches using the Brave Search API."""

    name: str = "Brave Image Search"
    args_schema: type[BaseModel] = ImageSearchParams
    header_schema: type[BaseModel] = ImageSearchHeaders

    description: str = (
        "A tool that performs image searches using the Brave Search API. "
        "Results are returned as structured JSON data."
    )

    search_url: str = Field(
        default_factory=lambda: api_url(
            "BRAVE_BASE_URL", "https://api.search.brave.com", "/res/v1/images/search"
        )
    )

    def _refine_request_payload(self, params: dict[str, Any]) -> dict[str, Any]:
        return params

    def _refine_response(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        # Explicit JSON nulls are not missing keys, so `or` rather than a
        # .get() default: {"results": null} / {"properties": null} must
        # read as absent, not crash.
        results = response.get("results") or []
        refined = []
        for result in results:
            properties = result.get("properties") or {}
            width = properties.get("width")
            height = properties.get("height")
            refined.append(
                {
                    "title": result.get("title"),
                    "url": properties.get("url"),
                    "dimensions": f"{width}x{height}" if width and height else None,
                }
            )
        return refined
