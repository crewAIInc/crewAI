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
    build_reviews_payload,
    project_review,
)


class PangolinfoEcommerceReviewsToolSchema(BaseModel):
    """Input schema for :class:`PangolinfoEcommerceReviewsTool`."""

    retailer: RetailerName = Field(
        ...,
        description=(
            "Retailer whose product reviews to fetch: walmart, target, "
            "bestbuy, homedepot, lowes, costco, or shopify."
        ),
    )
    product_id: str | int | None = Field(
        default=None,
        description="Retailer product ID as a string. Provide this or product_url.",
    )
    product_url: str | None = Field(
        default=None,
        max_length=2048,
        description="Retailer product URL. Provide this or product_id.",
    )
    country: str | None = Field(
        default=None,
        description=(
            "Optional two-letter storefront country. Walmart, Best Buy and "
            "Costco default to US and also support CA; Home Depot and Lowe's "
            "are US-only. Not used for Target."
        ),
    )
    page: int = Field(
        default=1,
        ge=1,
        le=300001,
        description="Reviews page (1-based).",
    )
    page_size: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description=(
            "Optional API page size. Omit to use the retailer's default; "
            "Walmart US accepts only 10."
        ),
    )
    max_reviews: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of projected reviews to return.",
    )
    include_merchant_reply: bool = Field(
        default=False,
        description="Include merchant responses when the API returns them.",
    )
    include_full_timestamps: bool = Field(
        default=False,
        description="Include each review's full created_at timestamp.",
    )


class PangolinfoEcommerceReviewsTool(BaseTool):
    """Fetch a trimmed, capped projection of retailer product reviews.

    The projection preserves the signals that distinguish genuine review
    corpora: verified purchase status and the syndicated/incentivized flags
    (including the raw ``syndication`` object when present). Merchant replies
    and full timestamps are opt-in so they do not crowd the default payload.
    """

    name: str = "Pangolinfo Ecommerce Reviews"
    description: str = (
        "Fetch product reviews by product ID or URL from Walmart, Target, "
        "Best Buy, Home Depot, Lowe's, Costco, or Shopify. Returns up to "
        "max_reviews trimmed reviews as JSON, preserving verified_purchase, "
        "is_syndicated and is_incentivized."
    )
    args_schema: type[BaseModel] = PangolinfoEcommerceReviewsToolSchema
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
        product_id: str | int | None = None,
        product_url: str | None = None,
        country: str | None = None,
        page: int = 1,
        page_size: int | None = None,
        max_reviews: int = 20,
        include_merchant_reply: bool = False,
        include_full_timestamps: bool = False,
        **kwargs: Any,
    ) -> str:
        try:
            payload = build_reviews_payload(
                retailer=retailer,
                product_id=product_id,
                product_url=product_url,
                country=country,
                page=page,
                page_size=page_size,
            )
        except ValueError as exc:
            return f"Error: {exc}"

        try:
            data = self._client.reviews(retailer, payload)
        except PangolinfoEcommerceError as exc:
            return f"Error: {exc}"

        raw_results = data.get("results") if isinstance(data, dict) else None
        reviews: list[dict[str, Any]] = []
        if isinstance(raw_results, list):
            reviews = [
                project_review(
                    result,
                    include_merchant_reply=include_merchant_reply,
                    include_full_timestamps=include_full_timestamps,
                )
                for result in raw_results
                if isinstance(result, dict)
            ][:max_reviews]

        output: dict[str, Any] = {"retailer": retailer, "reviews": reviews}
        pagination = data.get("pagination") if isinstance(data, dict) else None
        if pagination is not None:
            output["pagination"] = pagination

        return json.dumps(output, ensure_ascii=False)


__all__ = [
    "PangolinfoEcommerceReviewsTool",
    "PangolinfoEcommerceReviewsToolSchema",
]
