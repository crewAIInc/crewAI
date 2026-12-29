"""Kim Doosi Agent API tools for CrewAI.

Pay-per-call APIs (x402, USDC on Base) for Korean web data and agent
endpoint verification. Every tool is sample-first: by default it calls the
free ``?sample=1`` endpoint (schema + example, no payment, no account, no
API key). Paid calls happen only when ``sample=False`` and the
``KIMDOOSI_X402_PRIVATE_KEY`` env var holds a Base wallet key funded with
USDC.

Before signing, the 402 challenge is pinned: scheme, network, asset
(Circle Base USDC), EIP-712 domain name/version and payTo must match the
constants below, and the amount must be within the catalog price cap.
Nothing in the challenge body is trusted beyond those checks.

Catalog: https://kimdoosi.com/agent/apis.json
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import secrets
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, ConfigDict, Field


BASE = "https://kimdoosi.com/api/agent"
CATALOG_URL = "https://kimdoosi.com/agent/apis.json"
API_HOST = "kimdoosi.com"

# Payment pins. A 402 challenge that does not match every value here is
# rejected before any signature is produced.
PINNED_SCHEME = "exact"
PINNED_NETWORK = "eip155:8453"  # Base mainnet
PINNED_CHAIN_ID = 8453
PINNED_ASSET = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"  # Circle USDC on Base
PINNED_ASSET_NAME = "USD Coin"
PINNED_ASSET_VERSION = "2"
PINNED_PAY_TO = "0x2ad793ad3e35b28ea64c428b0882ffb186eb0ecc"
USDC_DECIMALS = 6

# name -> (max price USD per call, description)
ENDPOINTS: dict[str, tuple[float, str]] = {
    "read": (
        0.002,
        "Read a (Korean) web page as clean markdown. Handles EUC-KR and Naver markup.",
    ),
    "korea-search": (
        0.005,
        "Search Korean web via Naver (blog/news/web); read=1 adds top document markdown. $0.003 search-only.",
    ),
    "trust": (
        0.01,
        "Verify an x402 endpoint before paying: pay/caution/avoid verdict with reasons.",
    ),
    "recommend": (
        0.01,
        "Recommend x402 APIs for a need, ranked by real payer activity, live-verified.",
    ),
    "kr-risk": (
        0.02,
        "Korea exchange risk verdict for a token symbol (Upbit warnings, kimchi premium, liquidity).",
    ),
    "kimchi-regime": (
        0.01,
        "Kimchi premium (Upbit vs global) with percentile vs accumulated history.",
    ),
    "counterparty": (
        0.02,
        "Domain counterparty verdict before paying/contracting (RDAP, DNS, Korea layer).",
    ),
    "delivery-verdict": (
        0.02,
        "Verify a USDC settlement tx vs endpoint terms; refund-evidence receipt if undelivered.",
    ),
    "kr-events": (
        0.01,
        "Upbit+Bithumb listing/delisting/warning events from official Korean notices.",
    ),
}


class _SameHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects that leave https://kimdoosi.com."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != "https" or parsed.hostname != API_HOST:
            raise urllib.error.URLError(
                f"refusing cross-origin redirect to {parsed.hostname!r}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameHostRedirectHandler())


def _get(url: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != API_HOST:
        raise ValueError(f"refusing non-{API_HOST} URL: {url!r}")
    # Retry transient connection drops; never retry a 402 (payment challenge).
    last = ""
    for attempt in range(3):
        req = urllib.request.Request(  # noqa: S310
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "kimdoosi-agent-tools/1.0",
                **(headers or {}),
            },
        )
        try:
            with _OPENER.open(req, timeout=60) as resp:
                return int(resp.status), resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return int(e.code), e.read().decode("utf-8", "replace")
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            last = str(e)
            time.sleep(1 + attempt)
    return 0, json.dumps({"ok": False, "error": last})


def _loads(body: str) -> dict[str, Any]:
    try:
        data = json.loads(body)
        return data if isinstance(data, dict) else {"data": data}
    except json.JSONDecodeError:
        return {"raw": body[:4000]}


def call_api(
    name: str,
    params: dict[str, Any] | None = None,
    *,
    sample: bool | None = None,
) -> dict[str, Any]:
    """Call one Kim Doosi agent API.

    sample=None (default): free sample unless KIMDOOSI_X402_PRIVATE_KEY is set.
    sample=True: always the free ?sample=1 response. sample=False: paid call
    (requires the payer key; raises if missing or the challenge fails pinning).
    """
    if name not in ENDPOINTS:
        raise ValueError(f"unknown endpoint {name!r}; see {CATALOG_URL}")
    clean: dict[str, Any] = {
        k: v for k, v in (params or {}).items() if v is not None and v != ""
    }
    key = os.environ.get("KIMDOOSI_X402_PRIVATE_KEY", "")
    if sample is None:
        sample = not key
    if sample:
        clean["sample"] = "1"
    url = f"{BASE}/{name}?" + urllib.parse.urlencode(clean)
    status, body = _get(url)
    if status != 402 or sample:
        return {"status": status, **_loads(body)}
    if not key:
        raise RuntimeError(
            "402 received but KIMDOOSI_X402_PRIVATE_KEY is not set; "
            f"try the free sample first: {BASE}/{name}?sample=1"
        )
    return _pay_and_retry(url, body, key, ENDPOINTS[name][0])


def _pinned_requirement(
    challenge: dict[str, Any], max_price_usd: float
) -> tuple[dict[str, Any], int]:
    """Validate a 402 challenge against the payment pins.

    Returns (requirement, amount_atomic). Raises RuntimeError on any
    mismatch; the caller must not sign in that case.
    """
    accepts = challenge.get("accepts")
    if not isinstance(accepts, list) or not accepts:
        raise RuntimeError("402 challenge has no accepts list; not signing")
    cap = round(max_price_usd * 10**USDC_DECIMALS)
    for req in accepts:
        if not isinstance(req, dict):
            continue
        raw_extra = req.get("extra")
        extra: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
        if (
            req.get("scheme") != PINNED_SCHEME
            or req.get("network") != PINNED_NETWORK
            or str(req.get("asset", "")).lower() != PINNED_ASSET.lower()
            or str(req.get("payTo", "")).lower() != PINNED_PAY_TO.lower()
            or extra.get("name") != PINNED_ASSET_NAME
            or str(extra.get("version")) != PINNED_ASSET_VERSION
        ):
            continue
        raw_amount = req.get("amount")
        if not isinstance(raw_amount, (str, int)) or isinstance(raw_amount, bool):
            raise TypeError("402 amount is not an integer string; not signing")
        try:
            amount = int(raw_amount)
        except ValueError as e:
            raise RuntimeError("402 amount is not an integer; not signing") from e
        if str(amount) != str(raw_amount).strip() or not 1 <= amount <= cap:
            raise RuntimeError(
                f"402 amount {raw_amount!r} outside 1..{cap} atomic USDC "
                f"(cap ${max_price_usd}); not signing"
            )
        return req, amount
    raise RuntimeError(
        "402 challenge does not match pinned scheme/network/asset/payTo/"
        "domain; not signing"
    )


def _pay_and_retry(
    url: str, challenge_body: str, private_key: str, max_price_usd: float
) -> dict[str, Any]:
    """x402 exact scheme: sign EIP-3009 TransferWithAuthorization, retry once."""
    try:
        from eth_account import Account
        from eth_account.messages import encode_typed_data
    except ImportError as e:
        raise RuntimeError(
            "paid calls need eth-account: pip install eth-account"
        ) from e
    challenge = json.loads(challenge_body)
    if not isinstance(challenge, dict):
        raise TypeError("402 challenge is not a JSON object; not signing")
    req, amount = _pinned_requirement(challenge, max_price_usd)
    acct = Account.from_key(private_key)
    now = int(time.time())
    auth: dict[str, str] = {
        "from": acct.address,
        "to": PINNED_PAY_TO,
        "value": str(amount),
        "validAfter": str(now - 60),
        "validBefore": str(now + 300),
        "nonce": "0x" + secrets.token_hex(32),
    }
    typed: dict[str, Any] = {
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
            "TransferWithAuthorization": [
                {"name": "from", "type": "address"},
                {"name": "to", "type": "address"},
                {"name": "value", "type": "uint256"},
                {"name": "validAfter", "type": "uint256"},
                {"name": "validBefore", "type": "uint256"},
                {"name": "nonce", "type": "bytes32"},
            ],
        },
        "primaryType": "TransferWithAuthorization",
        "domain": {
            "name": PINNED_ASSET_NAME,
            "version": PINNED_ASSET_VERSION,
            "chainId": PINNED_CHAIN_ID,
            "verifyingContract": PINNED_ASSET,
        },
        "message": {
            **auth,
            "value": amount,
            "validAfter": int(auth["validAfter"]),
            "validBefore": int(auth["validBefore"]),
        },
    }
    sig = acct.sign_message(encode_typed_data(full_message=typed))
    payload: dict[str, Any] = {
        "x402Version": 2,
        "resource": challenge.get("resource"),
        "accepted": req,
        "payload": {
            "signature": "0x" + sig.signature.hex().removeprefix("0x"),
            "authorization": auth,
        },
        "extensions": challenge.get("extensions", {}),
    }
    header = base64.b64encode(json.dumps(payload).encode()).decode()
    status, body = _get(url, {"PAYMENT-SIGNATURE": header})
    return {"status": status, **_loads(body)}


class _KimDoosiBaseTool(BaseTool):
    model_config = ConfigDict(extra="allow")
    package_dependencies: list[str] = Field(default_factory=lambda: ["pydantic"])
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="KIMDOOSI_X402_PRIVATE_KEY",
                description="Optional. Base wallet key for paid x402 calls; "
                "unset = free sample responses only.",
                required=False,
            )
        ]
    )
    endpoint: str = ""

    def _call(self, params: dict[str, Any], sample: bool) -> str:
        return json.dumps(
            call_api(self.endpoint, params, sample=sample), ensure_ascii=False
        )[:8000]


class KimDoosiReadToolInput(BaseModel):
    url: str = Field(description="http(s) page URL to read as markdown")
    sample: bool = Field(default=True, description="True = free ?sample=1 response")


class KimDoosiReadTool(_KimDoosiBaseTool):
    name: str = "Kim Doosi Korean Web Reader"
    description: str = (
        "Read a (Korean) web page as clean markdown; handles EUC-KR and Naver "
        "markup. GET https://kimdoosi.com/api/agent/read, $0.002/call via x402 "
        "USDC on Base; free sample: https://kimdoosi.com/api/agent/read?sample=1"
    )
    args_schema: type[BaseModel] = KimDoosiReadToolInput
    endpoint: str = "read"

    def _run(self, url: str, sample: bool = True) -> str:
        return self._call({"url": url}, sample)


class KimDoosiKoreaSearchToolInput(BaseModel):
    q: str = Field(description="Korean search query")
    read: int = Field(default=0, description="1 adds top document markdown")
    sample: bool = Field(default=True)


class KimDoosiKoreaSearchTool(_KimDoosiBaseTool):
    name: str = "Kim Doosi Korea Search"
    description: str = (
        "Search Korean web via Naver blog/news/web with freshness dates; "
        "read=1 adds top document markdown. $0.003/call ($0.005 with read=1) "
        "via x402; free sample: https://kimdoosi.com/api/agent/korea-search?sample=1"
    )
    args_schema: type[BaseModel] = KimDoosiKoreaSearchToolInput
    endpoint: str = "korea-search"

    def _run(self, q: str, read: int = 0, sample: bool = True) -> str:
        return self._call({"q": q, "read": read}, sample)


class KimDoosiTrustToolInput(BaseModel):
    url: str = Field(description="x402 endpoint URL to verify before paying")
    sample: bool = Field(default=True)


class KimDoosiTrustTool(_KimDoosiBaseTool):
    name: str = "Kim Doosi Endpoint Trust Verdict"
    description: str = (
        "Verify an x402 endpoint before paying: pay/caution/avoid verdict with "
        "reasons. $0.01/call via x402; free sample: "
        "https://kimdoosi.com/api/agent/trust?sample=1"
    )
    args_schema: type[BaseModel] = KimDoosiTrustToolInput
    endpoint: str = "trust"

    def _run(self, url: str, sample: bool = True) -> str:
        return self._call({"url": url}, sample)


class KimDoosiRecommendToolInput(BaseModel):
    need: str = Field(description="plain words, e.g. 'korean web search'")
    max_price: float | None = Field(default=None, description="max USD per call")
    sample: bool = Field(default=True)


class KimDoosiRecommendTool(_KimDoosiBaseTool):
    name: str = "Kim Doosi Endpoint Recommend"
    description: str = (
        "Recommend x402 APIs for a need, ranked by real payer activity and "
        "live-verified. $0.01/call via x402; free sample: "
        "https://kimdoosi.com/api/agent/recommend?sample=1"
    )
    args_schema: type[BaseModel] = KimDoosiRecommendToolInput
    endpoint: str = "recommend"

    def _run(
        self, need: str, max_price: float | None = None, sample: bool = True
    ) -> str:
        return self._call({"need": need, "max_price": max_price}, sample)


class KimDoosiSymbolToolInput(BaseModel):
    symbol: str = Field(description="token symbol, e.g. BTC")
    sample: bool = Field(default=True)


class KimDoosiKrRiskTool(_KimDoosiBaseTool):
    name: str = "Kim Doosi Korea Exchange Risk"
    description: str = (
        "Korea exchange risk verdict for a token (Upbit warnings, kimchi "
        "premium, KRW liquidity). $0.02/call via x402; free sample: "
        "https://kimdoosi.com/api/agent/kr-risk?sample=1. Factual state, not "
        "investment advice."
    )
    args_schema: type[BaseModel] = KimDoosiSymbolToolInput
    endpoint: str = "kr-risk"

    def _run(self, symbol: str, sample: bool = True) -> str:
        return self._call({"symbol": symbol}, sample)


class KimDoosiKimchiRegimeTool(_KimDoosiBaseTool):
    name: str = "Kim Doosi Kimchi Premium Regime"
    description: str = (
        "Kimchi premium (Upbit vs global) with percentile vs accumulated "
        "history. $0.01/call via x402; free sample: "
        "https://kimdoosi.com/api/agent/kimchi-regime?sample=1"
    )
    args_schema: type[BaseModel] = KimDoosiSymbolToolInput
    endpoint: str = "kimchi-regime"

    def _run(self, symbol: str, sample: bool = True) -> str:
        return self._call({"symbol": symbol}, sample)


class KimDoosiCounterpartyToolInput(BaseModel):
    domain: str = Field(description="domain, e.g. example.com")
    sample: bool = Field(default=True)


class KimDoosiCounterpartyTool(_KimDoosiBaseTool):
    name: str = "Kim Doosi Domain Counterparty Verdict"
    description: str = (
        "Domain counterparty verdict before paying/contracting (RDAP, DNS, "
        "Korea layer). $0.02/call via x402; free sample: "
        "https://kimdoosi.com/api/agent/counterparty?sample=1"
    )
    args_schema: type[BaseModel] = KimDoosiCounterpartyToolInput
    endpoint: str = "counterparty"

    def _run(self, domain: str, sample: bool = True) -> str:
        return self._call({"domain": domain}, sample)


class KimDoosiDeliveryVerdictToolInput(BaseModel):
    tx: str = Field(description="Base USDC settlement tx hash")
    endpoint: str = Field(default="", description="paid endpoint URL to re-probe")
    sample: bool = Field(default=True)


class KimDoosiDeliveryVerdictTool(_KimDoosiBaseTool):
    name: str = "Kim Doosi Delivery Verdict"
    description: str = (
        "Verify a USDC settlement tx vs endpoint terms; refund-evidence "
        "receipt if undelivered. $0.02/call via x402; free sample: "
        "https://kimdoosi.com/api/agent/delivery-verdict?sample=1"
    )
    args_schema: type[BaseModel] = KimDoosiDeliveryVerdictToolInput
    endpoint: str = "delivery-verdict"

    def _run(self, tx: str, endpoint: str = "", sample: bool = True) -> str:
        return self._call({"tx": tx, "endpoint": endpoint}, sample)


class KimDoosiKrEventsToolInput(BaseModel):
    symbol: str = Field(default="", description="optional token symbol filter")
    days: int = Field(default=14, description="lookback days, max 60")
    sample: bool = Field(default=True)


class KimDoosiKrEventsTool(_KimDoosiBaseTool):
    name: str = "Kim Doosi Korea Listing Events"
    description: str = (
        "Upbit+Bithumb listing/delisting/warning events from official Korean "
        "notices. $0.01/call via x402; free sample: "
        "https://kimdoosi.com/api/agent/kr-events?sample=1"
    )
    args_schema: type[BaseModel] = KimDoosiKrEventsToolInput
    endpoint: str = "kr-events"

    def _run(self, symbol: str = "", days: int = 14, sample: bool = True) -> str:
        return self._call({"symbol": symbol, "days": days}, sample)
