from __future__ import annotations

import os
from typing import Any, Literal
from urllib.parse import urlparse

import requests


DEFAULT_BASE_URL = "https://scrapeapi.pangolinfo.com/api/v1/ecommerce"
DEFAULT_SEARCH_TIMEOUT_SECONDS = 60
DEFAULT_REVIEWS_TIMEOUT_SECONDS = 105

RETAILERS = (
    "walmart",
    "target",
    "bestbuy",
    "homedepot",
    "lowes",
    "costco",
    "shopify",
)
RetailerName = Literal[
    "walmart",
    "target",
    "bestbuy",
    "homedepot",
    "lowes",
    "costco",
    "shopify",
]

_COUNTRY_REQUIRED_RETAILERS = {"walmart", "bestbuy", "costco"}
_US_CA_COUNTRIES = {"US", "CA"}
_US_ONLY_SEARCH_RETAILERS = {"target", "homedepot", "lowes"}
_REVIEW_COUNTRY_US_ONLY_RETAILERS = {"homedepot", "lowes"}


class PangolinfoEcommerceError(Exception):
    """Raised when a Pangolinfo ecommerce request cannot be completed."""


def _clean_optional(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    return str(value).strip() or None


def _require_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    return value


def _normalize_country(value: Any) -> str | None:
    country = _clean_optional(value)
    return country.upper() if country else None


def _normalize_domain(value: Any) -> str | None:
    domain = _clean_optional(value)
    if not domain:
        return None
    if any(character.isspace() for character in domain):
        raise ValueError("domain must not contain whitespace.")
    if "://" in domain:
        parsed = urlparse(domain)
        domain = parsed.netloc or parsed.path
    domain = domain.split("/")[0].strip().lower()
    return domain or None


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return None


def build_search_payload(
    *,
    retailer: str,
    keyword: str,
    country: str | None = None,
    domain: str | None = None,
    page: int = 1,
    max_results: int = 10,
    zip_code: str | None = None,
) -> dict[str, Any]:
    """Build and validate a Pangolinfo ecommerce search request body."""

    if retailer not in RETAILERS:
        raise ValueError(f"retailer must be one of: {', '.join(RETAILERS)}.")

    clean_keyword = _clean_optional(keyword)
    if not clean_keyword:
        raise ValueError("keyword is required.")
    if len(clean_keyword) > 200:
        raise ValueError("keyword must be at most 200 characters.")

    page = _require_int("page", page)
    max_results = _require_int("max_results", max_results)
    if page < 1:
        raise ValueError("page must be at least 1.")
    if not 1 <= max_results <= 50:
        raise ValueError("max_results must be between 1 and 50.")

    normalized_country = _normalize_country(country)
    normalized_domain = _normalize_domain(domain)
    clean_zip_code = _clean_optional(zip_code)

    payload: dict[str, Any] = {"keyword": clean_keyword, "limit": max_results}

    if retailer == "shopify":
        if not normalized_domain:
            raise ValueError("domain is required for Shopify search.")
        if page != 1:
            raise ValueError("page is not supported for Shopify search.")
        if normalized_country is not None:
            raise ValueError(
                "country is not supported for Shopify search; use domain instead."
            )
        payload["domain"] = normalized_domain
    else:
        if normalized_domain is not None:
            raise ValueError("domain is only supported for Shopify search.")
        if page > 20:
            raise ValueError("page must be between 1 and 20 for this retailer.")
        if retailer == "walmart" and normalized_country == "CA" and page != 1:
            raise ValueError("Walmart Canada search only supports page 1.")

        if retailer in _COUNTRY_REQUIRED_RETAILERS:
            normalized_country = normalized_country or "US"
            if normalized_country not in _US_CA_COUNTRIES:
                raise ValueError("country must be US or CA for this retailer.")
            payload["country"] = normalized_country
        elif retailer in _US_ONLY_SEARCH_RETAILERS:
            if normalized_country is not None and normalized_country != "US":
                raise ValueError("country must be US for this retailer.")
            if normalized_country is not None:
                payload["country"] = normalized_country

        payload["page"] = page

    if clean_zip_code:
        payload["zipCode"] = clean_zip_code

    return payload


def _validate_review_page_size(
    retailer: str, country: str | None, page_size: int | None
) -> None:
    if page_size is None:
        return
    if retailer == "walmart":
        if country == "US" and page_size != 10:
            raise ValueError("page_size must be 10 or omitted for Walmart US reviews.")
        if country == "CA" and page_size > 100:
            raise ValueError("page_size must be between 1 and 100.")
    elif retailer == "target" and page_size > 50:
        raise ValueError("page_size must be between 1 and 50 for Target reviews.")
    elif retailer == "bestbuy":
        limit = 20 if country == "US" else 100
        if page_size > limit:
            raise ValueError(
                f"page_size must be between 1 and {limit} for Best Buy reviews."
            )
    elif page_size > 100:
        raise ValueError("page_size must be between 1 and 100.")


def build_reviews_payload(
    *,
    retailer: str,
    product_id: str | int | None = None,
    product_url: str | None = None,
    country: str | None = None,
    page: int = 1,
    page_size: int | None = None,
) -> dict[str, Any]:
    """Build and validate a Pangolinfo ecommerce reviews request body."""

    if retailer not in RETAILERS:
        raise ValueError(f"retailer must be one of: {', '.join(RETAILERS)}.")

    clean_product_id = _clean_optional(product_id)
    clean_product_url = _clean_optional(product_url)
    if clean_product_url and len(clean_product_url) > 2048:
        raise ValueError("product_url must be at most 2048 characters.")
    if not clean_product_id and not clean_product_url:
        raise ValueError("product_id or product_url is required.")

    page = _require_int("page", page)
    if not 1 <= page <= 300001:
        raise ValueError("page must be between 1 and 300001.")
    if page_size is not None:
        page_size = _require_int("page_size", page_size)
        if page_size < 1:
            raise ValueError("page_size must be at least 1.")

    normalized_country = _normalize_country(country)
    if normalized_country is not None and len(normalized_country) != 2:
        raise ValueError("country must be a two-letter country code.")

    effective_country = normalized_country
    if retailer in _COUNTRY_REQUIRED_RETAILERS:
        effective_country = normalized_country or "US"
        if effective_country not in _US_CA_COUNTRIES:
            raise ValueError("country must be US or CA for this retailer.")
    elif retailer in _REVIEW_COUNTRY_US_ONLY_RETAILERS:
        if normalized_country is not None and normalized_country != "US":
            raise ValueError("country must be US for this retailer.")
    elif retailer == "target":
        if normalized_country is not None:
            raise ValueError("country is not supported for Target reviews.")
        effective_country = None
    elif retailer == "shopify":
        effective_country = normalized_country

    _validate_review_page_size(retailer, effective_country, page_size)

    payload: dict[str, Any] = {"page": page, "includeNative": True}
    if clean_product_id:
        payload["productId"] = clean_product_id
    else:
        payload["productUrl"] = clean_product_url

    if effective_country is not None:
        payload["country"] = effective_country
    if page_size is not None:
        payload["pageSize"] = page_size

    return payload


def project_search_result(result: dict[str, Any]) -> dict[str, Any]:
    """Return the compact search fields exposed by the search tool."""

    field_aliases = (
        ("product_id", ("product_id", "productId", "id")),
        ("url", ("url", "product_url", "productUrl")),
        ("title", ("title", "name")),
        ("price", ("price", "current_price", "currentPrice")),
        ("currency", ("currency",)),
        ("rating", ("rating", "star", "average_rating", "averageRating")),
        (
            "review_count",
            ("review_count", "reviewCount", "reviews_count", "reviewsCount"),
        ),
        ("image_url", ("image_url", "imageUrl", "image")),
        ("brand", ("brand",)),
        ("seller", ("seller", "store")),
        ("available", ("available", "in_stock", "inStock", "stock_status")),
    )

    projected: dict[str, Any] = {}
    for field_name, aliases in field_aliases:
        value = _first_present(result, aliases)
        if value is not None:
            projected[field_name] = value
    return projected


def _find_flag(
    sources: tuple[dict[str, Any], ...], keys: tuple[str, ...]
) -> bool | None:
    for source in sources:
        value = _coerce_bool(_first_present(source, keys))
        if value is not None:
            return value
    return None


def project_review(
    result: dict[str, Any],
    *,
    include_merchant_reply: bool = False,
    include_full_timestamps: bool = False,
) -> dict[str, Any]:
    """Project one review while preserving syndication/incentivized signals."""

    syndication = result.get("syndication")
    syndication_dict = syndication if isinstance(syndication, dict) else {}
    native = result.get("native")
    native_dict = native if isinstance(native, dict) else {}

    is_syndicated = _find_flag(
        (result, syndication_dict, native_dict),
        ("isSyndicated", "is_syndicated", "IsSyndicated", "syndicated"),
    )
    if is_syndicated is None and _clean_optional(
        syndication_dict.get("externalSource")
    ):
        is_syndicated = True

    is_incentivized = _find_flag(
        (result, syndication_dict, native_dict),
        (
            "incentivized",
            "isIncentivized",
            "is_incentivized",
            "IsIncentivized",
            "incentivizedReview",
            "IncentivizedReview",
        ),
    )

    projected: dict[str, Any] = {}
    review_id = _first_present(result, ("reviewId", "review_id", "id"))
    if review_id is not None:
        projected["review_id"] = review_id

    rating = _first_present(result, ("star", "rating", "Rating"))
    if rating is not None:
        projected["rating"] = rating

    title = result.get("title")
    if title is not None:
        projected["title"] = title

    review_body = _first_present(result, ("content", "review_body", "body", "text"))
    if review_body is not None:
        projected["review_body"] = review_body

    verified_purchase = _coerce_bool(
        _first_present(
            result,
            ("purchased", "verified_purchase", "verifiedPurchase"),
        )
    )
    if verified_purchase is not None:
        projected["verified_purchase"] = verified_purchase

    if is_syndicated is not None:
        projected["is_syndicated"] = is_syndicated
    if is_incentivized is not None:
        projected["is_incentivized"] = is_incentivized
    if isinstance(syndication, dict) and syndication:
        projected["syndication"] = syndication

    date = result.get("date")
    if date is not None:
        projected["date"] = date

    if include_merchant_reply:
        merchant_reply = _first_present(
            result,
            ("merchantResponses", "merchant_replies", "merchant_reply"),
        )
        if merchant_reply:
            projected["merchant_reply"] = merchant_reply

    if include_full_timestamps:
        created_at = _first_present(result, ("createdAt", "created_at"))
        if created_at is not None:
            projected["created_at"] = created_at

    return projected


class PangolinfoEcommerceClient:
    """Small shared client for Pangolinfo's retailer search/review endpoints.

    The API key is read from ``PANGOLINFO_API_KEY`` unless one is supplied
    explicitly. Construction fails immediately when no key is available, so a
    misconfigured crew fails before any task runs rather than mid-task.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        resolved_api_key = api_key or os.getenv("PANGOLINFO_API_KEY")
        if not resolved_api_key:
            raise ValueError("PANGOLINFO_API_KEY environment variable is required.")
        self.api_key = resolved_api_key
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        if not self.base_url:
            raise ValueError("base_url must not be empty.")
        self.timeout_seconds = timeout_seconds

    def _timeout(self, default_timeout_seconds: int) -> float:
        return (
            self.timeout_seconds
            if self.timeout_seconds is not None
            else default_timeout_seconds
        )

    def _post(
        self,
        retailer: str,
        operation: str,
        payload: dict[str, Any],
        *,
        timeout_seconds: int,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/{retailer}/{operation}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._timeout(timeout_seconds),
            )
        except requests.RequestException as exc:
            raise PangolinfoEcommerceError(f"request failed: {exc}") from exc

        status_code = getattr(response, "status_code", None)
        if status_code is not None and status_code >= 400:
            detail = _clean_optional(getattr(response, "text", "")) or ""
            suffix = f": {detail[:500]}" if detail else ""
            raise PangolinfoEcommerceError(f"HTTP {status_code}{suffix}")

        try:
            envelope = response.json()
        except ValueError as exc:
            raise PangolinfoEcommerceError("response was not valid JSON.") from exc

        if not isinstance(envelope, dict):
            raise PangolinfoEcommerceError("response JSON must be an object.")

        code = envelope.get("code")
        if code != 0:
            message = _clean_optional(envelope.get("message")) or "unknown error"
            raise PangolinfoEcommerceError(f"Pangolinfo API error {code}: {message}")

        data = envelope.get("data")
        if isinstance(data, dict):
            return data
        if isinstance(data, list):
            return {"results": data}
        raise PangolinfoEcommerceError("response did not contain a data object.")

    def search(self, retailer: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post(
            retailer,
            "search",
            payload,
            timeout_seconds=DEFAULT_SEARCH_TIMEOUT_SECONDS,
        )

    def reviews(self, retailer: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post(
            retailer,
            "reviews",
            payload,
            timeout_seconds=DEFAULT_REVIEWS_TIMEOUT_SECONDS,
        )


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_REVIEWS_TIMEOUT_SECONDS",
    "DEFAULT_SEARCH_TIMEOUT_SECONDS",
    "RETAILERS",
    "PangolinfoEcommerceClient",
    "PangolinfoEcommerceError",
    "RetailerName",
    "build_reviews_payload",
    "build_search_payload",
    "project_review",
    "project_search_result",
]
