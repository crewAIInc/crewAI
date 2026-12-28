import json
from unittest.mock import patch

import pytest
import requests

from crewai_tools.tools.pangolinfo_ecommerce_tool.pangolinfo_ecommerce_reviews_tool import (
    PangolinfoEcommerceReviewsTool,
    PangolinfoEcommerceReviewsToolSchema,
)
from crewai_tools.tools.pangolinfo_ecommerce_tool.pangolinfo_ecommerce_search_tool import (
    PangolinfoEcommerceSearchTool,
    PangolinfoEcommerceSearchToolSchema,
)


CLIENT_POST = (
    "crewai_tools.tools.pangolinfo_ecommerce_tool.pangolinfo_client.requests.post"
)


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


@pytest.fixture
def tool_api_key(monkeypatch):
    monkeypatch.setenv("PANGOLINFO_API_KEY", "test_api_key")
    return "test_api_key"


@pytest.mark.parametrize(
    "tool_class", [PangolinfoEcommerceSearchTool, PangolinfoEcommerceReviewsTool]
)
def test_tools_fail_at_construction_without_api_key(tool_class, monkeypatch):
    monkeypatch.delenv("PANGOLINFO_API_KEY", raising=False)

    with pytest.raises(ValueError, match="PANGOLINFO_API_KEY"):
        tool_class()


def test_schema_defaults_are_context_safe():
    search_schema = PangolinfoEcommerceSearchToolSchema(
        retailer="walmart", keyword="wireless earbuds"
    )
    reviews_schema = PangolinfoEcommerceReviewsToolSchema(
        retailer="target", product_id="123"
    )

    assert search_schema.max_results == 10
    assert search_schema.zip_code is None
    assert reviews_schema.max_reviews == 20
    assert reviews_schema.include_merchant_reply is False
    assert reviews_schema.include_full_timestamps is False


@patch(CLIENT_POST)
def test_search_sends_country_and_limit_and_caps_results(mock_post, tool_api_key):
    mock_post.return_value = FakeResponse(
        {
            "code": 0,
            "message": "ok",
            "data": {
                "results": [
                    {
                        "product_id": "p1",
                        "url": "https://www.walmart.com/ip/1",
                        "title": "Widget",
                        "price": 19.99,
                        "currency": "USD",
                        "rating": 4.5,
                        "review_count": 42,
                        "image_url": "https://example.com/widget.jpg",
                        "brand": "Acme",
                        "seller": "Walmart",
                        "available": True,
                        "native": {"raw": "not projected"},
                    },
                    {
                        "product_id": "p2",
                        "url": "https://www.walmart.com/ip/2",
                        "title": "Widget 2",
                        "price": 29.99,
                        "currency": "USD",
                    },
                ],
                "pagination": {"page": 1, "has_more": True, "total": 42},
            },
        }
    )

    result = json.loads(
        PangolinfoEcommerceSearchTool()._run(
            retailer="walmart",
            keyword="widget",
            country="US",
            page=1,
            max_results=1,
        )
    )

    url = mock_post.call_args.args[0]
    payload = mock_post.call_args.kwargs["json"]
    headers = mock_post.call_args.kwargs["headers"]
    assert url.endswith("/walmart/search")
    assert headers["Authorization"] == "Bearer test_api_key"
    assert payload == {
        "keyword": "widget",
        "limit": 1,
        "country": "US",
        "page": 1,
    }
    assert [item["product_id"] for item in result["results"]] == ["p1"]
    assert "native" not in result["results"][0]
    assert result["pagination"]["total"] == 42


@patch(CLIENT_POST)
def test_search_forwards_zip_code_only_when_set(mock_post, tool_api_key):
    mock_post.return_value = FakeResponse(
        {"code": 0, "message": "ok", "data": {"results": []}}
    )
    tool = PangolinfoEcommerceSearchTool()

    tool._run(retailer="walmart", keyword="widget")
    without_zip = mock_post.call_args.kwargs["json"]
    assert "zipCode" not in without_zip

    tool._run(retailer="walmart", keyword="widget", zip_code="90210")
    with_zip = mock_post.call_args.kwargs["json"]
    assert with_zip["zipCode"] == "90210"


@patch(CLIENT_POST)
def test_shopify_search_uses_domain_without_country_or_page(mock_post, tool_api_key):
    mock_post.return_value = FakeResponse(
        {"code": 0, "message": "ok", "data": {"results": []}}
    )

    PangolinfoEcommerceSearchTool()._run(
        retailer="shopify",
        keyword="slow juicer",
        domain="Example.COM/products",
        max_results=5,
    )

    payload = mock_post.call_args.kwargs["json"]
    assert payload == {
        "keyword": "slow juicer",
        "limit": 5,
        "domain": "example.com",
    }


@patch(CLIENT_POST)
def test_shopify_search_rejects_page_two_without_http(mock_post, tool_api_key):
    result = PangolinfoEcommerceSearchTool()._run(
        retailer="shopify",
        keyword="slow juicer",
        domain="example.com",
        page=2,
    )

    assert result.startswith("Error: page is not supported")
    mock_post.assert_not_called()


@patch(CLIENT_POST)
def test_reviews_projection_preserves_flags_and_caps_results(mock_post, tool_api_key):
    mock_post.return_value = FakeResponse(
        {
            "code": 0,
            "message": "ok",
            "data": {
                "results": [
                    {
                        "reviewId": "r1",
                        "star": "5.0",
                        "title": "Great",
                        "content": "Works well.",
                        "purchased": True,
                        "date": "2026-12-01",
                        "createdAt": "2026-12-01T10:00:00Z",
                        "merchantResponses": [{"content": "Thanks"}],
                        "syndication": {"externalSource": "bazaarvoice"},
                        "native": {"raw": "not projected"},
                    },
                    {
                        "reviewId": "r2",
                        "star": "1.0",
                        "title": "Bad",
                        "content": "Broke quickly.",
                        "purchased": False,
                        "date": "2026-12-02",
                        "createdAt": "2026-12-02T10:00:00Z",
                        "syndication": {
                            "isSyndicated": False,
                            "incentivized": True,
                        },
                    },
                    {
                        "reviewId": "r3",
                        "star": "4.0",
                        "title": "Good",
                        "content": "Exceeded by max_reviews.",
                        "purchased": True,
                        "date": "2026-12-03",
                    },
                ],
                "pagination": {"page": 1, "pageSize": 20, "hasNext": True},
            },
        }
    )

    result = json.loads(
        PangolinfoEcommerceReviewsTool()._run(
            retailer="target",
            product_id=123,
            max_reviews=2,
        )
    )

    payload = mock_post.call_args.kwargs["json"]
    assert payload == {
        "page": 1,
        "includeNative": True,
        "productId": "123",
    }

    first, second = result["reviews"]
    assert first == {
        "review_id": "r1",
        "rating": "5.0",
        "title": "Great",
        "review_body": "Works well.",
        "verified_purchase": True,
        "is_syndicated": True,
        "syndication": {"externalSource": "bazaarvoice"},
        "date": "2026-12-01",
    }
    assert second["is_syndicated"] is False
    assert second["is_incentivized"] is True
    assert "merchant_reply" not in first
    assert "created_at" not in first


@patch(CLIENT_POST)
def test_reviews_opt_ins_add_merchant_reply_and_full_timestamp(mock_post, tool_api_key):
    mock_post.return_value = FakeResponse(
        {
            "code": 0,
            "message": "ok",
            "data": {
                "results": [
                    {
                        "reviewId": "r1",
                        "star": "5.0",
                        "title": "Great",
                        "content": "Works well.",
                        "purchased": True,
                        "date": "2026-12-01",
                        "createdAt": "2026-12-01T10:00:00Z",
                        "merchantResponses": [{"content": "Thanks"}],
                        "native": {
                            "is_syndicated": True,
                            "is_incentivized": False,
                        },
                    }
                ]
            },
        }
    )

    result = json.loads(
        PangolinfoEcommerceReviewsTool()._run(
            retailer="target",
            product_url="https://www.target.com/p/-/A-123",
            include_merchant_reply=True,
            include_full_timestamps=True,
        )
    )

    review = result["reviews"][0]
    assert review["merchant_reply"] == [{"content": "Thanks"}]
    assert review["created_at"] == "2026-12-01T10:00:00Z"
    assert review["is_syndicated"] is True
    assert review["is_incentivized"] is False


@patch(CLIENT_POST)
def test_walmart_us_reviews_reject_non_ten_page_size_without_http(
    mock_post, tool_api_key
):
    result = PangolinfoEcommerceReviewsTool()._run(
        retailer="walmart",
        product_id="123",
        page_size=20,
    )

    assert result.startswith("Error: page_size must be 10")
    mock_post.assert_not_called()


@patch(CLIENT_POST)
def test_request_exception_returns_error_string(mock_post, tool_api_key):
    mock_post.side_effect = requests.ConnectionError("connection refused")

    result = PangolinfoEcommerceSearchTool()._run(
        retailer="walmart", keyword="widget"
    )

    assert result.startswith("Error: request failed: connection refused")


def test_top_level_exports():
    import crewai_tools

    assert crewai_tools.PangolinfoEcommerceSearchTool is PangolinfoEcommerceSearchTool
    assert crewai_tools.PangolinfoEcommerceReviewsTool is PangolinfoEcommerceReviewsTool
    assert "PangolinfoEcommerceSearchTool" in crewai_tools.__all__
    assert "PangolinfoEcommerceReviewsTool" in crewai_tools.__all__
