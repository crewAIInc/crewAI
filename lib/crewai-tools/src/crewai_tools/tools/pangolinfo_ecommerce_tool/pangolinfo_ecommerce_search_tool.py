from __future__ import annotations

import json
from typing import Any

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field, PrivateAttr

from crewai_tools.tools.pangolinfo_ecommerce_tool.pangolinfo_client import (
    DEFAULT_BASE_URL,
    PangolinfoEcommerceClient,
    PangolinfoEcommerceError,
    RetailerName,
    build_search_payload,
    project_search_result,
)


class PangolinfoEcommerceSearchToolSchema(BaseModel):
    """Input schema for :class:`PangolinfoEcommerceSearchTool`."""

    retailer: RetailerName = Field(
        ...,
        description=(
            "Retailer to search: walmart, target, bestbuy, homedepot, "
            "lowes, costco, or shopify."
        ),
    )
    keyword: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Product search keyword.",
    )
    country: str | None = Field(
        default=None,
        description=(
            "Optional two-letter storefront country. Walmart, Best Buy and "
            "Costco default to US and also support CA; Target, Home Depot "
            "and Lowe's are US-only. Not used for Shopify."
        ),
    )
    domain: str | None = Field(
        default=None,
        description="Shopify storefront domain. Required when retailer is shopify.",
    )
    page: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Search page (1-based). Not supported for Shopify search.",
    )
    max_results: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of search results to return.",
    )
    zip_code: str | None = Field(
        default=None,
        description=(
            "Optional ZIP/postal code for this call. When set, it is forwarded "
            "as zipCode; omit it to use the endpoint default."
        ),
    )


class PangolinfoEcommerceSearchTool(BaseTool):
    """Search products across Pangolinfo-supported retailers.

    This tool is intentionally separate from the reviews tool: product and
    price lookups do not carry review pagination or review-specific fields.
    It returns a compact JSON projection capped by ``max_results`` (default
    10) so search results stay bounded in an agent's context.
    """

    name: str = "Pangolinfo Ecommerce Search"
    description: str = (
        "Search products by keyword on Walmart, Target, Best Buy, Home Depot, "
        "Lowe's, Costco, or a Shopify storefront (domain required for Shopify). "
        "Returns up to max_results trimmed product results as JSON."
    )
    args_schema: type[BaseModel] = PangolinfoEcommerceSearchToolSchema
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="PANGOLINFO_API_KEY",
                description="API key for Pangolinfo",
                required=True,
            )
        ]
    )

    _client: PangolinfoEcommerceClient = PrivateAttr()

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._client = PangolinfoEcommerceClient(
            api_key=api_key,
            base_url=base_url or DEFAULT_BASE_URL,
            timeout_seconds=timeout_seconds,
        )

    def _run(
        self,
        retailer: RetailerName,
        keyword: str,
        country: str | None = None,
        domain: str | None = None,
        page: int = 1,
        max_results: int = 10,
        zip_code: str | None = None,
        **kwargs: Any,
    ) -> str:
        try:
            payload = build_search_payload(
                retailer=retailer,
                keyword=keyword,
                country=country,
                domain=domain,
                page=page,
                max_results=max_results,
                zip_code=zip_code,
            )
        except ValueError as exc:
            return f"Error: {exc}"

        try:
            data = self._client.search(retailer, payload)
        except PangolinfoEcommerceError as exc:
            return f"Error: {exc}"

        raw_results = data.get("results") if isinstance(data, dict) else None
        results: list[dict[str, Any]] = []
        if isinstance(raw_results, list):
            results = [
                project_search_result(result)
                for result in raw_results
                if isinstance(result, dict)
            ][:max_results]

        output: dict[str, Any] = {
            "retailer": retailer,
            "keyword": payload["keyword"],
            "page": payload.get("page", page),
            "results": results,
        }
        pagination = data.get("pagination") if isinstance(data, dict) else None
        if pagination is not None:
            output["pagination"] = pagination

        return json.dumps(output, ensure_ascii=False)


__all__ = [
    "PangolinfoEcommerceSearchTool",
    "PangolinfoEcommerceSearchToolSchema",
]
