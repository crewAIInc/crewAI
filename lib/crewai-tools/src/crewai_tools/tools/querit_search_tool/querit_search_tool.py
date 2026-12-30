"""Tool for searching the web with the Querit Search API."""

import os
from typing import Any, TypeAlias

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, ConfigDict, Field
import requests


QueritSearchResponse: TypeAlias = dict[str, Any]
TIME_RANGE_PATTERN = r"^([dwmy][1-9][0-9]*|\d{4}-\d{2}-\d{2}to\d{4}-\d{2}-\d{2})$"


class QueritSearchToolSchema(BaseModel):
    """Input schema for QueritSearchTool."""

    query: str
    count: int | None = Field(default=None, ge=1)
    site_include: list[str] | None = None
    site_exclude: list[str] | None = None
    time_range: str | None = Field(default=None, pattern=TIME_RANGE_PATTERN)
    country_include: list[str] | None = Field(
        default=None,
        description=(
            "Only return results from these countries. Use full lowercase names: "
            "argentina, australia, brazil, canada, colombia, france, germany, india, "
            "indonesia, japan, mexico, nigeria, philippines, south korea, spain, "
            "united kingdom, united states."
        ),
    )
    language_include: list[str] | None = Field(
        default=None,
        description=(
            "Only return results in these languages. Use lowercase names: english, "
            "japanese, korean, german, french, spanish, portuguese, russian."
        ),
    )


class QueritSearchTool(BaseTool):
    """Search the web with the Querit Search API."""

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    name: str = "Querit Search"
    description: str = (
        "Search the web with the Querit Search API and return result URLs and "
        "snippets, with optional site, date, country, and language filters."
    )
    args_schema: type[BaseModel] = QueritSearchToolSchema
    search_url: str = "https://api.querit.ai/v1/search"
    api_key: str | None = Field(default_factory=lambda: os.getenv("QUERIT_API_KEY"))
    count: int = Field(default=10, ge=1)
    site_include: list[str] | None = None
    site_exclude: list[str] | None = None
    time_range: str | None = None
    country_include: list[str] | None = None
    language_include: list[str] | None = None
    timeout: int = Field(default=30, gt=0)
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(name="QUERIT_API_KEY", description="Querit API key", required=True)
        ]
    )

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the tool and ensure the Querit API key is configured."""
        super().__init__(**kwargs)
        if not self.api_key:
            raise ValueError(
                "QUERIT_API_KEY environment variable is required for QueritSearchTool"
            )

    @staticmethod
    def _pick(runtime_value: Any, default_value: Any) -> Any:
        """Use a runtime value when provided, otherwise the tool default."""
        return default_value if runtime_value is None else runtime_value

    def _run(self, query: str, **kwargs: Any) -> QueritSearchResponse:
        """Search Querit and return the JSON response.

        Raises:
            RuntimeError: If the HTTP request fails or the response reports an error code.
            TypeError: If the response is not a JSON object.
        """
        payload: QueritSearchResponse = {
            "query": query,
            "count": self._pick(kwargs.get("count"), self.count),
        }

        site_include = self._pick(kwargs.get("site_include"), self.site_include)
        site_exclude = self._pick(kwargs.get("site_exclude"), self.site_exclude)
        time_range = self._pick(kwargs.get("time_range"), self.time_range)
        country_include = self._pick(
            kwargs.get("country_include"), self.country_include
        )
        language_include = self._pick(
            kwargs.get("language_include"), self.language_include
        )

        filters: dict[str, Any] = {}
        if site_include is not None or site_exclude is not None:
            sites: dict[str, list[str]] = {}
            if site_include is not None:
                sites["include"] = site_include
            if site_exclude is not None:
                sites["exclude"] = site_exclude
            filters["sites"] = sites
        if time_range is not None:
            filters["timeRange"] = {"date": time_range}
        if country_include is not None:
            filters["geo"] = {"countries": {"include": country_include}}
        if language_include is not None:
            filters["languages"] = {"include": language_include}
        if filters:
            payload["filters"] = filters

        try:
            response = requests.post(
                self.search_url,
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.HTTPError as error:
            status = getattr(error.response, "status_code", "unknown")
            detail = getattr(error.response, "text", str(error))[:500]
            raise RuntimeError(
                f"Querit API request failed with status {status}: {detail}"
            ) from error
        except requests.RequestException as error:
            raise RuntimeError(f"Querit API request failed: {error}") from error

        data = response.json()
        if not isinstance(data, dict):
            raise TypeError("Querit API response must be a JSON object")
        error_code = data.get("error_code")
        if error_code is not None and error_code != 200:
            message = f"Querit API request failed with error code {error_code}"
            error_msg = data.get("error_msg")
            if error_msg:
                message += f": {error_msg}"
            search_id = data.get("search_id")
            if search_id is not None:
                message += f" (search_id: {search_id})"
            raise RuntimeError(message)
        return data
