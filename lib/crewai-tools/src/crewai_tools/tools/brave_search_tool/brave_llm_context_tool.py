from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.brave_search_tool.base import BraveSearchToolBase
from crewai_tools.tools.brave_search_tool.schemas import (
    LLMContextHeaders,
    LLMContextParams,
)
from crewai_tools.utilities.api_url import api_url


class BraveLLMContextTool(BraveSearchToolBase):
    """A tool that retrieves context for LLM usage from the Brave Search API."""

    name: str = "Brave LLM Context"
    args_schema: type[BaseModel] = LLMContextParams
    header_schema: type[BaseModel] = LLMContextHeaders

    description: str = (
        "A tool that retrieves context for LLM usage from the Brave Search API. "
        "Results are returned as structured JSON data."
    )

    search_url: str = Field(
        default_factory=lambda: api_url(
            "BRAVE_BASE_URL", "https://api.search.brave.com", "/res/v1/llm/context"
        )
    )

    def _refine_request_payload(self, params: dict[str, Any]) -> dict[str, Any]:
        return params

    def _refine_response(self, response: dict[str, Any]) -> Any:
        """The LLM Context response schema is fairly simple. Return as is."""
        return response
