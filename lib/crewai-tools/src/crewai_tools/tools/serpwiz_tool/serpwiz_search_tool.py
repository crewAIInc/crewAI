import logging
import os
from typing import Any, TypedDict

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
import requests

from crewai_tools.utilities.api_url import api_url


logger = logging.getLogger(__name__)

RESULTS_PER_PAGE = 10


class OrganicResult(TypedDict, total=False):
    """Organic search result data."""

    title: str
    link: str
    snippet: str
    position: int | None
    date: str


class SearchParameters(TypedDict, total=False):
    """Search parameters used for the query."""

    q: str
    gl: str
    hl: str


class FormattedResults(TypedDict, total=False):
    """Formatted search results from the SerpWiz API."""

    searchParameters: SearchParameters
    organic: list[OrganicResult]
    knowledgePanel: dict[str, Any]
    relatedSearches: list[str]


class SerpWizSearchToolSchema(BaseModel):
    """Input for SerpWizSearchTool."""

    search_query: str = Field(
        ..., description="Mandatory search query you want to use to search the internet"
    )


class SerpWizSearchTool(BaseTool):
    """Search Google through the SerpWiz API.

    The API returns 10 results per page, so ``n_results`` above 10 fetches
    additional pages.
    """

    name: str = "Search the internet with SerpWiz"
    description: str = (
        "A tool that can be used to search the internet (Google results) "
        "with a search_query."
    )
    args_schema: type[BaseModel] = SerpWizSearchToolSchema
    base_url: str = Field(
        default_factory=lambda: api_url("SERPWIZ_BASE_URL", "https://api.serpwiz.com")
    )
    n_results: int = 10
    country: str | None = ""
    locale: str | None = ""
    timeout: int = 30
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="SERPWIZ_API_KEY", description="API key for SerpWiz", required=True
            ),
            EnvVar(
                name="SERPWIZ_BASE_URL",
                description="API url for SerpWiz search",
                required=False,
            ),
        ]
    )

    def _fetch_page(self, search_query: str, page: int) -> dict[str, Any]:
        """Fetch one page of results from SerpWiz."""
        params: dict[str, str | int] = {"q": search_query, "page": page}
        if self.country:
            params["gl"] = self.country
        if self.locale:
            params["hl"] = self.locale

        headers = {"X-API-Key": os.environ["SERPWIZ_API_KEY"]}

        response = None
        try:
            response = requests.get(
                f"{self.base_url}/v1/google/search",
                headers=headers,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            error_msg = f"Error making request to SerpWiz API: {e}"
            if response is not None and hasattr(response, "content"):
                error_msg += f"\nResponse content: {response.content.decode('utf-8', errors='replace')}"
            logger.error(error_msg)
            raise
        if not isinstance(data, dict):
            raise ValueError("Unexpected response from SerpWiz API")
        return data

    @staticmethod
    def _process_organic_results(results: list[Any]) -> list[OrganicResult]:
        """Map SerpWiz results to the organic result format."""
        processed: list[OrganicResult] = []
        for result in results:
            if not isinstance(result, dict) or "url" not in result:
                logger.warning(f"Skipping malformed organic result: {result}")
                continue
            item: OrganicResult = {
                "title": result.get("title", ""),
                "link": result["url"],
                "snippet": result.get("description", ""),
                "position": result.get("position"),
            }
            if result.get("date"):
                item["date"] = result["date"]
            processed.append(item)
        return processed

    def _run(self, **kwargs: Any) -> FormattedResults:
        """Execute the search operation."""
        search_query: str | None = kwargs.get("search_query") or kwargs.get("query")
        if not search_query:
            raise ValueError("search_query is required")

        organic: list[OrganicResult] = []
        first_page: dict[str, Any] = {}
        page = 1
        while len(organic) < self.n_results:
            data = self._fetch_page(search_query, page)
            if page == 1:
                first_page = data
            results = data.get("results") or []
            organic.extend(self._process_organic_results(results))
            if not results or not data.get("next_page"):
                break
            page += 1

        search_parameters: SearchParameters = {"q": search_query}
        if self.country:
            search_parameters["gl"] = self.country
        if self.locale:
            search_parameters["hl"] = self.locale

        formatted: FormattedResults = {
            "searchParameters": search_parameters,
            "organic": organic[: self.n_results],
        }
        knowledge_panel = first_page.get("knowledge_panel")
        if isinstance(knowledge_panel, dict) and knowledge_panel:
            formatted["knowledgePanel"] = knowledge_panel
        related = first_page.get("related_keywords")
        if isinstance(related, dict):
            keywords = [
                k["keyword"]
                for k in related.get("keywords") or []
                if isinstance(k, dict) and k.get("keyword")
            ]
            if keywords:
                formatted["relatedSearches"] = keywords
        return formatted
