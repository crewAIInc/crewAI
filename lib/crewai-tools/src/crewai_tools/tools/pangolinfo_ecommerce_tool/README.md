# Pangolinfo Ecommerce Tools

Two CrewAI tools backed by one shared Pangolinfo client:

- `PangolinfoEcommerceSearchTool`: keyword product search with a capped,
  trimmed result projection.
- `PangolinfoEcommerceReviewsTool`: product reviews by ID or URL with a
  capped projection that preserves verified-purchase status and the
  syndicated/incentivized flags.

Supported retailers: Walmart, Target, Best Buy, Home Depot, Lowe's, Costco,
and Shopify storefronts.

## Installation

```shell
pip install crewai[tools]
```

## Configuration

Both tools read `PANGOLINFO_API_KEY` from the environment and fail at
construction when it is missing:

```bash
export PANGOLINFO_API_KEY="your_api_key_here"
```

Get a key from Pangolinfo's dashboard. The API is documented at
https://docs.pangolinfo.com/.

## Examples

### Search products

```python
from crewai_tools import PangolinfoEcommerceSearchTool

tool = PangolinfoEcommerceSearchTool()
result = tool.run(
    retailer="walmart",
    keyword="wireless earbuds",
    country="US",
    max_results=10,
)
```

For Shopify search, pass the storefront `domain` instead of `country`/`page`:

```python
result = tool.run(
    retailer="shopify",
    keyword="slow juicer",
    domain="example.com",
    max_results=10,
)
```

`zip_code` is a per-call search argument. When set, it is forwarded as
`zipCode`; when omitted, no ZIP parameter is sent. Check the current endpoint
documentation for ZIP support on a specific retailer.

### Fetch reviews

```python
from crewai_tools import PangolinfoEcommerceReviewsTool

tool = PangolinfoEcommerceReviewsTool()
result = tool.run(
    retailer="target",
    product_id="12345678",
    max_reviews=20,
)
```

The default review projection includes rating, title, body,
verified-purchase status, `is_syndicated`, `is_incentivized`, and date.
Merchant replies and full timestamps are opt-in via
`include_merchant_reply` and `include_full_timestamps`.

## Notes

- Search defaults to `max_results=10` (maximum 50).
- Reviews default to `max_reviews=20` (maximum 100) and are truncated
  client-side after projection.
- Walmart US reviews accept a page size of 10 only; omit `page_size` to use
  each retailer's default.
