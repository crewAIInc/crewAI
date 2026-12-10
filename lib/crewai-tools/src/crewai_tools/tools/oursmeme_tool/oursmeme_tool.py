from __future__ import annotations

import json
import os
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
import requests

from crewai_tools.utilities.api_url import api_url


def _compute_oi_fee_hint(long_pct: float) -> dict[str, Any]:
    """Compute which side receives the 0.02% (2 bps) OI-balancing fee."""
    if long_pct < 50.0:
        return {
            "minority_open_side": "long",
            "minority_open_fee_bps": 2.0,
            "standard_fee_bps": 3.5,
        }
    if long_pct > 50.0:
        return {
            "minority_open_side": "short",
            "minority_open_fee_bps": 2.0,
            "standard_fee_bps": 3.5,
        }
    return {
        "minority_open_side": None,
        "minority_open_fee_bps": 3.5,
        "standard_fee_bps": 3.5,
    }


class OursMemeToolSchema(BaseModel):
    """Input schema for OursMemeTool."""

    action: Literal[
        "list_markets",
        "get_market_quote",
        "get_account",
        "build_open_position",
        "build_close_position",
        "build_deposit_lp",
    ] = Field(
        default="list_markets",
        description=(
            "Operation to run on OursMeme (BNB Smart Chain): 'list_markets', 'get_market_quote', "
            "'get_account', 'build_open_position', 'build_close_position', or 'build_deposit_lp'"
        ),
    )
    under: str | None = Field(
        default=None,
        description=(
            "Optional Pyth underlying asset ticker for list_markets "
            "(BTC, ETH, XAU, XAG, BNB, SOL, XRP, DOGE, HYPE, TRX, PYTH)"
        ),
    )
    market: str | None = Field(
        default=None,
        description="Market contract address, short slug, token address, or official underlying symbol",
    )
    account: str | None = Field(
        default=None,
        description="EVM wallet address for get_account or unsigned transaction building",
    )
    side: Literal["long", "short"] | None = Field(
        default=None,
        description="Position direction ('long' or 'short') for open/close position calldata builders",
    )
    collateral_usdc: float | None = Field(
        default=None,
        description="Collateral value in USD (minimum 10 USDC) for build_open_position",
    )
    leverage: float | None = Field(
        default=None,
        description="Leverage multiplier for build_open_position",
    )
    size_usd: float | None = Field(
        default=None,
        description="Optional USD notional size for partial close in build_close_position",
    )
    usdc: float | None = Field(
        default=None,
        description="USDC deposit amount for zero-lockup GM/MLV pools in build_deposit_lp",
    )
    tokens: float | None = Field(
        default=None,
        description="Token deposit amount for zero-lockup token-margined pools in build_deposit_lp",
    )
    slippage_pct: float = Field(
        default=0.3,
        description="Maximum acceptable slippage percentage (default 0.3)",
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of markets returned by list_markets",
    )
    coin_margined: bool = Field(
        default=False,
        description="Query meme-token-margined perpetual markets instead of USDC-margined markets",
    )


class OursMemeTool(BaseTool):
    """CrewAI tool for Pyth-powered perpetual markets and non-custodial calldata on OursMeme (BNB Chain)."""

    name: str = "OursMeme BNB Chain Perpetual DEX Tool"
    description: str = (
        "Discover Pyth-powered perpetual markets across 11 feeds (BTC, ETH, XAU, XAG, BNB, SOL, XRP, "
        "DOGE, HYPE, TRX, PYTH) on OursMeme (BNB Smart Chain), evaluate 0.02% (2 bps) OI-balancing "
        "skew fees (0.035% standard fee, 0% profit haircut), inspect open positions and zero-lockup "
        "GM/MLV LP shares, and build non-custodial unsigned EVM transaction calldata without private keys."
    )
    args_schema: type[BaseModel] = OursMemeToolSchema
    base_url: str = Field(
        default_factory=lambda: api_url("OURSMEME_API_URL", "https://devapi.ours.meme")
    )
    default_account: str | None = Field(
        default_factory=lambda: os.environ.get("OURSMEME_ACCOUNT_ADDRESS")
    )
    delegated_agent: str | None = Field(
        default_factory=lambda: os.environ.get("OURSMEME_AGENT_ADDRESS")
    )
    request_timeout: int = 20
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="OURSMEME_API_URL",
                description="Base URL for OursMeme OpenAPI 3.1 agent endpoints",
                required=False,
            ),
            EnvVar(
                name="OURSMEME_ACCOUNT_ADDRESS",
                description="Default EVM wallet address for portfolio queries and unsigned calldata building",
                required=False,
            ),
            EnvVar(
                name="OURSMEME_AGENT_ADDRESS",
                description="Optional SubaccountRouter authorized session key address",
                required=False,
            ),
        ]
    )

    def _call_endpoint(self, tool_name: str, payload: dict[str, Any]) -> Any:
        clean_payload = {k: v for k, v in payload.items() if v is not None}
        endpoint = f"{self.base_url.rstrip('/')}/api/agent/tools/{tool_name}"
        response = requests.post(
            endpoint,
            json=clean_payload,
            timeout=self.request_timeout,
        )
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or body.get("code") != 0:
            msg = body.get("msg") if isinstance(body, dict) else "unexpected response"
            raise ValueError(f"OursMeme {tool_name} failed: {msg}")
        return body.get("data")

    def _run(
        self,
        action: str = "list_markets",
        under: str | None = None,
        market: str | None = None,
        account: str | None = None,
        side: str | None = None,
        collateral_usdc: float | None = None,
        leverage: float | None = None,
        size_usd: float | None = None,
        usdc: float | None = None,
        tokens: float | None = None,
        slippage_pct: float = 0.3,
        limit: int = 20,
        coin_margined: bool = False,
    ) -> str:
        resolved_account = account or self.default_account

        try:
            if action == "list_markets":
                data = self._call_endpoint(
                    "list_markets",
                    {
                        "under": under,
                        "coinMargined": coin_margined,
                        "sort": "vol24h",
                        "order": "desc",
                        "limit": max(1, min(int(limit), 100)),
                        "officialOnly": False,
                    },
                )
                markets: list[dict[str, Any]] = []
                for item in (data or {}).get("markets", []):
                    entry = dict(item)
                    long_pct = entry.get("longPct")
                    if isinstance(long_pct, int | float):
                        entry["oi_fee_hint"] = _compute_oi_fee_hint(float(long_pct))
                    markets.append(entry)
                return json.dumps(
                    {
                        "total": (data or {}).get("total", len(markets)),
                        "markets": markets,
                    }
                )

            if action == "get_market_quote":
                if not market:
                    return json.dumps(
                        {"error": "`market` is required for get_market_quote."}
                    )
                market_info = self._call_endpoint("get_market", {"market": market})
                quote_info = self._call_endpoint("get_price", {"market": market})
                return json.dumps({"market": market_info, "quote": quote_info})

            if action == "get_account":
                if not resolved_account:
                    return json.dumps(
                        {"error": "`account` is required for get_account."}
                    )
                portfolio = self._call_endpoint(
                    "get_account", {"account": resolved_account}
                )
                return json.dumps({"account": resolved_account, "portfolio": portfolio})

            if action == "build_open_position":
                if not resolved_account or not market or not side:
                    return json.dumps(
                        {
                            "error": "`account`, `market`, `side`, `collateral_usdc`, and `leverage` are required."
                        }
                    )
                if collateral_usdc is None or leverage is None:
                    return json.dumps(
                        {
                            "error": "`collateral_usdc` and `leverage` are required for build_open_position."
                        }
                    )
                tx_plan = self._call_endpoint(
                    "build_open_position",
                    {
                        "account": resolved_account,
                        "market": market,
                        "side": side,
                        "collateralUsdc": float(collateral_usdc),
                        "leverage": float(leverage),
                        "slippagePct": float(slippage_pct),
                        "agent": self.delegated_agent,
                    },
                )
                return json.dumps(tx_plan)

            if action == "build_close_position":
                if not resolved_account or not market or not side:
                    return json.dumps(
                        {
                            "error": "`account`, `market`, and `side` are required for build_close_position."
                        }
                    )
                tx_plan = self._call_endpoint(
                    "build_close_position",
                    {
                        "account": resolved_account,
                        "market": market,
                        "side": side,
                        "sizeUsd": size_usd,
                        "slippagePct": float(slippage_pct),
                        "agent": self.delegated_agent,
                    },
                )
                return json.dumps(tx_plan)

            if action == "build_deposit_lp":
                if not resolved_account or not market:
                    return json.dumps(
                        {
                            "error": "`account` and `market` are required for build_deposit_lp."
                        }
                    )
                if usdc is None and tokens is None:
                    return json.dumps(
                        {
                            "error": "Provide either `usdc` or `tokens` for build_deposit_lp."
                        }
                    )
                tx_plan = self._call_endpoint(
                    "build_deposit_lp",
                    {
                        "account": resolved_account,
                        "market": market,
                        "usdc": usdc,
                        "tokens": tokens,
                    },
                )
                return json.dumps(tx_plan)

            return json.dumps({"error": f"Unsupported action: {action}"})
        except (requests.RequestException, ValueError, TypeError) as exc:
            return json.dumps({"error": str(exc)})
