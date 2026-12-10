import json
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
import requests

from crewai_tools.tools.tinyfish_tools._client import (
    MISSING_KEY,
    api_key_env_var,
    error_text,
    headers,
    resolve_api_key,
)


class TinyFishSearchInput(BaseModel):
    query: str = Field(..., description="The search query", max_length=2000)
    domain_type: Literal["web", "news", "research_paper"] = Field(
        default="web",
        description="'web' for web pages, 'news' for news articles, 'research_paper' for academic papers",
    )
    location: str | None = Field(
        default=None,
        description="Country code for geo-targeted results, e.g. 'US', 'DE'",
    )
    language: str | None = Field(
        default=None, description="Language code for results, e.g. 'en', 'de'"
    )
    include_domains: list[str] | None = Field(
        default=None, description="Only return results from these domains"
    )
    exclude_domains: list[str] | None = Field(
        default=None, description="Never return results from these domains"
    )
    recency_minutes: int | None = Field(
        default=None,
        ge=1,
        le=5256000,
        description="Only results from the past N minutes. Do not combine with after_date or before_date",
    )
    after_date: str | None = Field(
        default=None, description="Only results after this date (YYYY-MM-DD)"
    )
    before_date: str | None = Field(
        default=None, description="Only results before this date (YYYY-MM-DD)"
    )
    page: int = Field(
        default=0, ge=0, le=10, description="Result page, starting from 0"
    )


class TinyFishSearchTool(BaseTool):
    name: str = "TinyFish Search"
    description: str = (
        "Search the web, news or research papers with TinyFish and get ranked results "
        "(title, url, snippet) as JSON. Filter by recency, date window, country, "
        "language and domain. Use it to find pages about a topic; use TinyFish Fetch "
        "to read the pages you found."
    )
    args_schema: type[BaseModel] = TinyFishSearchInput
    api_key: str | None = None
    search_url: str = "https://api.search.tinyfish.ai"
    timeout: int = 30
    env_vars: list[EnvVar] = Field(default_factory=api_key_env_var)
    package_dependencies: list[str] = Field(default_factory=lambda: ["requests"])

    def _run(
        self,
        query: str,
        domain_type: str = "web",
        location: str | None = None,
        language: str | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        recency_minutes: int | None = None,
        after_date: str | None = None,
        before_date: str | None = None,
        page: int = 0,
        **_: Any,
    ) -> str:
        api_key = resolve_api_key(self.api_key)
        if not api_key:
            return MISSING_KEY
        if recency_minutes is not None and (after_date or before_date):
            return (
                "Error: use either recency_minutes or after_date/before_date, not both"
            )

        params: dict[str, Any] = {"query": query, "page": page}
        if domain_type != "web":
            params["domain_type"] = domain_type
        optional = {
            "location": location,
            "language": language,
            "recency_minutes": recency_minutes,
            "after_date": after_date,
            "before_date": before_date,
        }
        params.update({k: v for k, v in optional.items() if v is not None})
        if include_domains:
            params["include_domains"] = ",".join(include_domains)
        if exclude_domains:
            params["exclude_domains"] = ",".join(exclude_domains)

        try:
            resp = requests.get(
                self.search_url,
                params=params,
                headers=headers(api_key),
                timeout=self.timeout,
            )
        except requests.Timeout:
            return "TinyFish Search timed out. Please try again."
        except requests.RequestException as exc:
            return f"TinyFish Search request failed: {exc}"
        if resp.status_code >= 300:
            return error_text("Search", resp)
        data = resp.json()
        return json.dumps(
            {"query": data.get("query", query), "results": data.get("results", [])},
            ensure_ascii=False,
        )
