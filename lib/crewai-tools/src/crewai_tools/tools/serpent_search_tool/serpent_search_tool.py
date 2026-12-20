import os

from crewai.tools import BaseTool
from pydantic import BaseModel, Field
import requests


class SerpentSearchInput(BaseModel):
    query: str = Field(min_length=1, description="Web search query")
    country: str = Field(default="us", pattern="^[a-z]{2}$", description="Country code")
    limit: int = Field(default=5, ge=1, le=10, description="Maximum results")


class SerpentSearchTool(BaseTool):
    """Search the web with Serpent. Set SERPENT_API_KEY before use."""

    name: str = "Serpent web search"
    description: str = "Find ranked titles, links and snippets for a query and country."
    args_schema: type[BaseModel] = SerpentSearchInput

    def _run(
        self, query: str, country: str = "us", limit: int = 5
    ) -> list[dict[str, str]]:
        settings = SerpentSearchInput(query=query, country=country, limit=limit)
        key = os.getenv("SERPENT_API_KEY")
        if not key:
            raise ValueError("Set SERPENT_API_KEY before searching.")
        response = requests.get(
            "https://apiserpent.com/api/search/quick",
            headers={"X-API-Key": key},
            params={
                "q": query,
                "country": country,
                "num": settings.limit,
                "format": "full",
            },
            timeout=60,
            allow_redirects=False,
        )
        response.raise_for_status()
        if not 200 <= response.status_code < 300:
            raise ValueError("Unexpected Serpent response status.")
        data = response.json()
        if not isinstance(data, dict) or data.get("success") is False:
            raise ValueError("Serpent search failed.")
        rows = data.get("results")
        if isinstance(rows, dict):
            rows = rows.get("organic")
        if not isinstance(rows, list):
            raise TypeError("Unexpected Serpent search response.")
        results = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            item = {
                k: row[k] if isinstance(row.get(k), str) else ""
                for k in ("title", "url", "snippet")
            }
            if any(item.values()):
                results.append(item)
            if len(results) >= settings.limit:
                break
        return results
