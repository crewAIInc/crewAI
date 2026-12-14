from collections.abc import Sequence
import json
import os
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from crewai_tools.utilities.api_url import base_url_override


load_dotenv()
try:
    from tavily import AsyncTavilyClient, TavilyClient  # type: ignore[import-untyped]

    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False


class TavilySearchToolSchema(BaseModel):
    """Input schema for TavilySearchTool."""

    query: str = Field(..., description="The search query string.")


class TavilySearchTool(BaseTool):
    """Tool that uses the Tavily Search API to perform web searches.

    Attributes:
        client: An instance of TavilyClient.
        async_client: An instance of AsyncTavilyClient.
        name: The name of the tool.
        description: A description of the tool's purpose.
        args_schema: The schema for the tool's arguments.
        api_key: The Tavily API key.
        proxies: Optional proxies for the API requests.
        search_depth: The depth of the search.
        topic: The topic to focus the search on.
        time_range: The time range for the search.
        days: The number of days to search back.
        max_results: The maximum number of results to return.
        include_domains: A list of domains to include in the search.
        exclude_domains: A list of domains to exclude from the search.
        include_answer: Whether to include a direct answer to the query.
        include_raw_content: Whether to include the raw content of the search results.
        include_images: Whether to include images in the search results.
        timeout: The timeout for the search request in seconds.
        max_content_length_per_result: Maximum length for the 'content' of each search result.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    client: Any | None = None
    async_client: Any | None = None
    name: str = "Tavily Search"
    description: str = (
        "A tool that performs web searches using the Tavily Search API. "
        "It returns a JSON object containing the search results."
    )
    args_schema: type[BaseModel] = TavilySearchToolSchema
    api_key: str | None = Field(
        default_factory=lambda: os.getenv("TAVILY_API_KEY"),
        description="The Tavily API key. If not provided, it will be loaded from the environment variable TAVILY_API_KEY.",
    )
    proxies: dict[str, str] | None = Field(
        default=None,
        description="Optional proxies to use for the Tavily API requests.",
    )
    search_depth: Literal["basic", "advanced", "fast", "ultra-fast"] = Field(
        default="basic", description="The depth of the search."
    )
    topic: Literal["general", "news", "finance"] = Field(
        default="general", description="The topic to focus the search on."
    )
    time_range: Literal["day", "week", "month", "year", "d", "w", "m", "y"] | None = (
        Field(default=None, description="The time range for the search.")
    )
    days: int = Field(default=7, description="The number of days to search back.")
    max_results: int = Field(
        default=5, description="The maximum number of results to return."
    )
    include_domains: Sequence[str] | None = Field(
        default=None, description="A list of domains to include in the search."
    )
    exclude_domains: Sequence[str] | None = Field(
        default=None, description="A list of domains to exclude from the search."
    )
    include_answer: bool | Literal["basic", "advanced"] = Field(
        default=False, description="Whether to include a direct answer to the query."
    )
    include_raw_content: bool | Literal["markdown", "text"] = Field(
        default=False,
        description="Whether to include the raw content of the search results.",
    )
    include_images: bool = Field(
        default=False, description="Whether to include images in the search results."
    )
    chunks_per_source: int | None = Field(
        default=None,
        ge=1,
        le=3,
        description="Maximum content chunks per source; unavailable for ultra-fast search.",
    )
    include_domains_mode: Literal["restrict", "prefer"] | None = Field(
        default=None,
        description="Restrict results to include_domains or prefer them. Requires include_domains.",
    )
    start_date: str | None = Field(
        default=None, description="Earliest result date, in YYYY-MM-DD format."
    )
    end_date: str | None = Field(
        default=None, description="Latest result date, in YYYY-MM-DD format."
    )
    country: str | None = Field(
        default=None, description="Country to boost for general-topic searches."
    )
    language: str | None = Field(
        default=None, description="Language to boost, as a code or English name."
    )
    filter_by_language: bool | None = Field(
        default=None,
        description="Filter results to language instead of only boosting them.",
    )
    auto_parameters: bool | None = Field(
        default=None,
        description="Automatically configure unspecified search parameters. Explicit tool settings take precedence.",
    )
    exact_match: bool | None = Field(
        default=None, description="Require exact quoted phrases in the query."
    )
    safe_search: bool | None = Field(
        default=None,
        description="Filter unsafe content; unavailable for fast and ultra-fast search.",
    )
    include_image_descriptions: bool | None = Field(
        default=None,
        description="Include descriptions for images when include_images is enabled.",
    )
    include_favicon: bool | None = Field(
        default=None, description="Include a favicon URL for each result."
    )
    include_usage: bool | None = Field(
        default=None, description="Include credit usage in the response."
    )
    include_published_date: bool | None = Field(
        default=None,
        description="Include each result's publication date (beta, best effort).",
    )
    filter_by_published_date: bool | None = Field(
        default=None,
        description="Remove undated results when a date filter is active (beta).",
    )
    timeout: float = Field(
        default=60, description="The timeout for the search request in seconds."
    )
    max_content_length_per_result: int = Field(
        default=1000,
        description="Maximum length for the 'content' of each search result to avoid context window issues.",
    )
    package_dependencies: list[str] = Field(default_factory=lambda: ["tavily-python"])
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="TAVILY_API_KEY",
                description="API key for Tavily search service",
                required=True,
            ),
            EnvVar(
                name="TAVILY_BASE_URL",
                description="API url for Tavily",
                required=False,
            ),
        ]
    )

    @model_validator(mode="after")
    def validate_search_options(self) -> Self:
        if (
            self.start_date is not None or self.end_date is not None
        ) and "days" in self.model_fields_set:
            raise ValueError("days cannot be combined with start_date or end_date")
        if self.include_domains_mode is not None and not self.include_domains:
            raise ValueError("include_domains_mode requires include_domains")
        if self.filter_by_language and not self.language:
            raise ValueError("filter_by_language requires language")
        if self.chunks_per_source is not None and self.search_depth == "ultra-fast":
            raise ValueError("chunks_per_source is unavailable for ultra-fast search")
        if self.safe_search and self.search_depth in {"fast", "ultra-fast"}:
            raise ValueError(
                "safe_search is unavailable for fast and ultra-fast search"
            )
        if self.country is not None and self.topic != "general":
            raise ValueError("country is only available for the general topic")
        return self

    def _optional_search_params(self) -> dict[str, Any]:
        """Keep unconfigured options out of requests, preserving explicit False."""
        return {
            name: value
            for name in (
                "chunks_per_source",
                "include_domains_mode",
                "start_date",
                "end_date",
                "country",
                "language",
                "filter_by_language",
                "auto_parameters",
                "exact_match",
                "safe_search",
                "include_image_descriptions",
                "include_favicon",
                "include_usage",
                "include_published_date",
                "filter_by_published_date",
            )
            if (value := getattr(self, name)) is not None
        }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if TAVILY_AVAILABLE:
            self.client = TavilyClient(
                api_key=self.api_key,
                proxies=self.proxies,
                client_name="crewai",
                api_base_url=base_url_override("TAVILY_BASE_URL"),
            )
            self.async_client = AsyncTavilyClient(
                api_key=self.api_key,
                proxies=self.proxies,
                client_name="crewai",
                api_base_url=base_url_override("TAVILY_BASE_URL"),
            )
        else:
            try:
                import subprocess

                import click
            except ImportError as e:
                raise ImportError(
                    "The 'tavily-python' package is required. 'click' and 'subprocess' are also needed to assist with installation if the package is missing. "
                    "Please install 'tavily-python' manually (e.g., 'pip install tavily-python') and ensure 'click' and 'subprocess' are available."
                ) from e

            if click.confirm(
                "You are missing the 'tavily-python' package, which is required for TavilySearchTool. Would you like to install it?"
            ):
                try:
                    subprocess.run(["uv", "add", "tavily-python"], check=True)  # noqa: S607
                    raise ImportError(
                        "'tavily-python' has been installed. Please restart your Python application to use the TavilySearchTool."
                    )
                except subprocess.CalledProcessError as e:
                    raise ImportError(
                        f"Attempted to install 'tavily-python' but failed: {e}. "
                        f"Please install it manually to use the TavilySearchTool."
                    ) from e
            else:
                raise ImportError(
                    "The 'tavily-python' package is required to use the TavilySearchTool. "
                    "Please install it with: uv add tavily-python"
                )

    def _run(
        self,
        query: str,
    ) -> str:
        """Synchronously performs a search using the Tavily API.
        Content of each result is truncated to `max_content_length_per_result`.

        Args:
            query: The search query string.

        Returns:
            A JSON string containing the search results with truncated content.
        """
        if not self.client:
            raise ValueError(
                "Tavily client is not initialized. Ensure 'tavily-python' is installed and API key is set."
            )

        raw_results = self.client.search(
            query=query,
            search_depth=self.search_depth,
            topic=self.topic,
            time_range=self.time_range,
            days=(
                None
                if self.start_date is not None or self.end_date is not None
                else self.days
            ),
            max_results=self.max_results,
            include_domains=self.include_domains,
            exclude_domains=self.exclude_domains,
            include_answer=self.include_answer,
            include_raw_content=self.include_raw_content,
            include_images=self.include_images,
            timeout=self.timeout,
            **self._optional_search_params(),
        )

        if (
            isinstance(raw_results, dict)
            and "results" in raw_results
            and isinstance(raw_results["results"], list)
        ):
            for item in raw_results["results"]:
                if (
                    isinstance(item, dict)
                    and "content" in item
                    and isinstance(item["content"], str)
                ):
                    if len(item["content"]) > self.max_content_length_per_result:
                        item["content"] = (
                            item["content"][: self.max_content_length_per_result]
                            + "..."
                        )

        return json.dumps(raw_results, indent=2)

    async def _arun(
        self,
        query: str,
    ) -> str:
        """Asynchronously performs a search using the Tavily API.
        Content of each result is truncated to `max_content_length_per_result`.

        Args:
            query: The search query string.

        Returns:
            A JSON string containing the search results with truncated content.
        """
        if not self.async_client:
            raise ValueError(
                "Tavily async client is not initialized. Ensure 'tavily-python' is installed and API key is set."
            )

        raw_results = await self.async_client.search(
            query=query,
            search_depth=self.search_depth,
            topic=self.topic,
            time_range=self.time_range,
            days=(
                None
                if self.start_date is not None or self.end_date is not None
                else self.days
            ),
            max_results=self.max_results,
            include_domains=self.include_domains,
            exclude_domains=self.exclude_domains,
            include_answer=self.include_answer,
            include_raw_content=self.include_raw_content,
            include_images=self.include_images,
            timeout=self.timeout,
            **self._optional_search_params(),
        )

        if (
            isinstance(raw_results, dict)
            and "results" in raw_results
            and isinstance(raw_results["results"], list)
        ):
            for item in raw_results["results"]:
                if (
                    isinstance(item, dict)
                    and "content" in item
                    and isinstance(item["content"], str)
                ):
                    if len(item["content"]) > self.max_content_length_per_result:
                        item["content"] = (
                            item["content"][: self.max_content_length_per_result]
                            + "..."
                        )

        return json.dumps(raw_results, indent=2)
