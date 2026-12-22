import json
import os
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
import requests

from crewai_tools.utilities.api_url import api_url


class ZapTollTokenVerdictToolSchema(BaseModel):
    """Input for ZapToll Token Verdict."""

    address: str = Field(
        ...,
        description=(
            "Token mint or contract address, or a wallet address. "
            "Solana base58 or EVM 0x address."
        ),
    )
    chain: (
        Literal["solana", "ethereum", "base", "bsc", "arbitrum", "polygon"] | None
    ) = Field(
        default=None,
        description=(
            "Chain to check. Defaults to solana for a base58 address and "
            "ethereum for a 0x address."
        ),
    )
    kind: Literal["auto", "token", "wallet"] | None = Field(
        default=None,
        description=(
            "'auto' (default) detects a token or a wallet. Set 'token' or "
            "'wallet' to insist on one."
        ),
    )


class ZapTollTokenVerdictTool(BaseTool):
    """Pre-trade risk grade (A to F) for a crypto token or wallet, via ZapToll.

    ZapToll is a pay-per-call data API for AI agents. This tool calls its
    `token_verdict` endpoint, which costs 20 credits ($0.02) per check. New API
    keys start with 5,000 free credits and need no card:
    `curl -X POST https://zaptoll.com/v1/keys`.

    The grade is a risk signal built from on-chain and market checks. It is not
    financial advice and does not guarantee a token is safe.
    """

    name: str = "ZapToll Token Risk Check"
    description: str = (
        "Check the risk of a crypto token or wallet before trading it. Returns a "
        "grade from A (low risk) to F, a 0-100 score, plain-language reasons, "
        "the checks that passed or failed, and a market snapshot. Supports "
        "Solana and EVM chains (ethereum, base, bsc, arbitrum, polygon). "
        "A risk signal only, not financial advice."
    )
    args_schema: type[BaseModel] = ZapTollTokenVerdictToolSchema
    base_url: str = Field(
        default_factory=lambda: api_url(
            "ZAPTOLL_BASE_URL", "https://api.zaptoll.com", "/v1/crypto/token-verdict"
        )
    )
    timeout: int = 60
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="ZAPTOLL_API_KEY",
                description=(
                    "ZapToll API key. Get a free one with 5,000 credits: "
                    "POST https://zaptoll.com/v1/keys"
                ),
                required=True,
            ),
            EnvVar(
                name="ZAPTOLL_BASE_URL",
                description="Optional proxy base URL for ZapToll",
                required=False,
            ),
        ]
    )

    def _run(
        self,
        address: str,
        chain: str | None = None,
        kind: str | None = None,
    ) -> str:
        api_key = os.getenv("ZAPTOLL_API_KEY")
        if not api_key:
            return (
                "ZAPTOLL_API_KEY is not set. Get a free key with 5,000 credits "
                "(no card) by sending POST https://zaptoll.com/v1/keys, then set "
                "it as ZAPTOLL_API_KEY."
            )

        params: dict[str, str] = {"address": address}
        if chain:
            params["chain"] = chain
        if kind:
            params["kind"] = kind

        try:
            response = requests.get(
                self.base_url,
                params=params,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            return f"ZapToll request failed: {e}"

        if response.status_code != 200:
            return self._error_message(response)

        try:
            data = response.json()
        except ValueError:
            return "ZapToll returned a response that is not valid JSON."
        return json.dumps(self._summarize(data), indent=2)

    @staticmethod
    def _error_message(response: requests.Response) -> str:
        detail = ""
        try:
            error = response.json().get("error", {})
            detail = error.get("message", "")
        except (ValueError, AttributeError):
            pass
        if response.status_code == 401:
            return "ZapToll rejected the API key (401). Check ZAPTOLL_API_KEY."
        if response.status_code == 402:
            return (
                "ZapToll credits are used up (402). Top up at https://zaptoll.com "
                "or create a new free key."
            )
        suffix = f": {detail}" if detail else ""
        return f"ZapToll returned HTTP {response.status_code}{suffix}"

    @staticmethod
    def _summarize(data: dict[str, Any]) -> dict[str, Any]:
        """Keep the fields an agent needs; drop the bulky raw check payloads."""
        keys = (
            "address",
            "chain",
            "kind",
            "grade",
            "score",
            "verdict",
            "confidence",
            "summary",
            "reasons",
            "positives",
            "unavailable_checks",
            "disclaimer",
            "as_of",
            "credits_charged",
            "balance_credits",
        )
        result = {k: data[k] for k in keys if k in data}
        checks = data.get("checks")
        if isinstance(checks, list):
            result["checks"] = [
                {
                    "id": c.get("id"),
                    "status": c.get("status"),
                    "detail": c.get("detail"),
                }
                for c in checks
                if isinstance(c, dict)
            ]
        market = data.get("market")
        if isinstance(market, dict):
            result["market"] = {
                k: market.get(k)
                for k in (
                    "price_usd",
                    "liquidity_usd",
                    "volume_24h_usd",
                    "price_change_24h_pct",
                )
                if k in market
            }
        return result
