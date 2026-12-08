import datetime
import json
import logging
import os
from typing import Any

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field, PrivateAttr
import requests


logger = logging.getLogger(__name__)

SEARCHAPI_BASE_URL = "https://www.searchapi.io/api/v1/search"

# Top-level response keys returned by each engine. Used to trim the primary
# result arrays to n_results while preserving the engine-specific raw JSON
# structure (SearchApi returns organic_results, news_results, video_results,
# etc. depending on the engine - we keep that shape, just limit the count).
ENGINE_RESULT_KEYS: dict[str, tuple[str, ...]] = {
    "google": (
        "organic_results",
        "news_results",
        "shopping_results",
        "answer_box",
        "knowledge_graph",
        "top_stories",
        "people_also_ask",
        "related_searches",
        "inline_shopping",
        "local_results",
    ),
    "google_news": ("news_results", "top_stories"),
    "google_shopping": ("shopping_results",),
    "google_jobs": ("jobs_results",),
    "youtube": ("video_results",),
    "bing": ("organic_results",),
    "baidu": ("organic_results",),
}

SUPPORTED_ENGINES = tuple(sorted(ENGINE_RESULT_KEYS))


def _save_results_to_file(content: str) -> None:
    """Saves the search results to a file."""
    try:
        filename = f"searchapi_results_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
        with open(filename, "w") as file:
            file.write(content)
        logger.info("Results saved to %s", filename)
    except OSError as e:
        logger.error("Failed to save results to file: %s", e)
        raise


class SearchApiDevToolSchema(BaseModel):
    """Input for SearchApiDevTool."""

    search_query: str = Field(
        ..., description="Mandatory search query you want to use to search the internet"
    )


class SearchApiDevTool(BaseTool):
    """Search the internet with SearchApi across 100+ real-time SERP engines.

    The agent selects the engine per query (``google`` by default, plus
    ``google_news``, ``google_shopping``, ``google_jobs``, ``youtube``,
    ``bing`` and ``baidu``). SearchApi handles proxy rotation and CAPTCHA
    solving server-side and returns structured JSON, which this tool keeps
    in its engine-native shape (trimmed to ``n_results``).
    """

    name: str = "Search the internet with SearchApi"
    description: str = (
        "A multi-engine search tool powered by SearchApi. Use it to search the "
        "internet and get structured JSON results. The agent picks the engine via "
        "the 'engine' parameter: 'google' (default, general web), 'google_news', "
        "'google_shopping' (product/shopping results), 'google_jobs' (job listings), "
        "'youtube' (video results), 'bing' or 'baidu'. Requires the SEARCHAPI_API_KEY "
        "environment variable to be set."
    )
    args_schema: type[BaseModel] = SearchApiDevToolSchema
    base_url: str = SEARCHAPI_BASE_URL
    engine: str = "google"
    n_results: int = 10
    save_file: bool = False
    page: int = 0
    country: str | None = None
    location: str | None = None
    locale: str | None = None
    device: str | None = None
    timeout: int = 30
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="SEARCHAPI_API_KEY",
                description="API key for SearchApi.io",
                required=True,
            ),
        ]
    )
    _api_key: str | None = PrivateAttr(default=None)

    def __init__(self, api_key: str | None = None, **kwargs: Any) -> None:
        """Initialize the tool with an optional API key override.

        If ``api_key`` is not provided, the ``SEARCHAPI_API_KEY`` environment
        variable is used.
        """
        super().__init__(**kwargs)
        self._api_key = api_key or os.getenv("SEARCHAPI_API_KEY")

    def _get_api_key(self) -> str:
        """Returns the SearchApi API key (explicit arg or environment)."""
        api_key = self._api_key or os.getenv("SEARCHAPI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "SEARCHAPI_API_KEY environment variable is not set. "
                "Set it to your SearchApi key (https://www.searchapi.io) or "
                "pass api_key=<your key> when constructing the tool."
            )
        return api_key

    def _validate_engine(self, engine: str) -> None:
        """Raises if the engine is not supported."""
        if engine not in ENGINE_RESULT_KEYS:
            raise ValueError(
                f"Invalid engine: {engine}. Must be one of: {', '.join(SUPPORTED_ENGINES)}"
            )

    def _build_params(self, search_query: str, engine: str, page: int) -> dict[str, Any]:
        """Builds the query parameters for the SearchApi request."""
        params: dict[str, Any] = {"engine": engine, "q": search_query}
        if page > 0:
            # page is 0-indexed; only send it when paginating (default is the
            # first page, so we avoid sending a redundant query parameter).
            params["page"] = page

        if self.country:
            params["gl"] = self.country
        if self.location:
            # location and gl are mutually exclusive on SearchApi; location wins
            # when both are provided so we never send conflicting geo params.
            params["location"] = self.location
            params.pop("gl", None)
        if self.locale:
            params["hl"] = self.locale
        if self.device:
            params["device"] = self.device

        return params

    def _make_api_request(self, params: dict[str, Any]) -> dict[str, Any]:
        """Makes the GET request to SearchApi and returns the parsed JSON."""
        headers = {"Authorization": f"Bearer {self._get_api_key()}"}

        response = None
        try:
            response = requests.get(
                self.base_url,
                params=params,
                headers=headers,
                timeout=self.timeout,
                # Never follow redirects: the API key is sent as an Authorization
                # header, so a (compromised or unexpected) redirect must not let
                # it be forwarded to another origin.
                allow_redirects=False,
            )
        except requests.exceptions.RequestException as e:
            logger.error("Error making request to SearchApi: %s", e)
            raise

        if response.status_code != 200:
            hint = _status_hint(response.status_code)
            detail = response.text[:500] if response.text else ""
            error_msg = f"SearchApi API error (status {response.status_code}): {hint}"
            if detail:
                error_msg += f" - {detail}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        try:
            results = response.json()
        except ValueError as e:
            logger.error("Error decoding JSON response: %s", e)
            if response.text:
                logger.error("Response content: %s", response.text[:500])
            raise

        if not results:
            logger.error("Empty response from SearchApi")
            raise ValueError("Empty response from SearchApi")

        return dict(results)

    def _truncate_results(self, results: dict[str, Any], engine: str) -> dict[str, Any]:
        """Trims the engine's primary result arrays to n_results."""
        trimmed: dict[str, Any] = {}
        result_keys = ENGINE_RESULT_KEYS.get(engine, ())
        for key, value in results.items():
            if key in result_keys and isinstance(value, list):
                trimmed[key] = value[: self.n_results]
            else:
                trimmed[key] = value
        return trimmed

    def _run(self, **kwargs: Any) -> dict[str, Any]:
        """Executes the SearchApi search operation."""
        search_query: str | None = kwargs.get("search_query") or kwargs.get("query")
        if not search_query:
            raise ValueError("search_query is required")

        engine: str = (kwargs.get("engine") or self.engine).lower()
        self._validate_engine(engine)

        page: int = int(kwargs.get("page", self.page))
        save_file: bool = bool(kwargs.get("save_file", self.save_file))

        params = self._build_params(search_query, engine, page)
        results = self._make_api_request(params)

        formatted: dict[str, Any] = {
            "searchParameters": {
                "engine": engine,
                "q": search_query,
                "page": page,
                **results.get("searchParameters", {}),
            },
            **self._truncate_results(results, engine),
        }

        usage = results.get("usage")
        if usage is not None:
            formatted["usage"] = usage

        if save_file:
            _save_results_to_file(json.dumps(formatted, indent=2))

        return formatted


def _status_hint(status_code: int) -> str:
    """Returns a human-readable hint for a non-2xx SearchApi status code."""
    hints: dict[int, str] = {
        400: "bad request - check the query and engine parameters",
        401: "unauthorized - check that the SEARCHAPI_API_KEY is valid",
        402: "payment required - the SearchApi account has no remaining quota",
        403: "forbidden - the API key does not allow access to this engine",
        404: "not found - the engine does not exist",
        429: "rate limited - too many requests, slow down and retry later",
    }
    if status_code in hints:
        return hints[status_code]
    if status_code >= 500:
        return "server error - SearchApi is having issues, retry later"
    return "unexpected error"
