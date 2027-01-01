"""x402 Bazaar token-verdict: a pre-trade safety check for on-chain tokens.

The tool asks x402 Bazaar's token-verdict service to screen a token on one of 13
EVM chains or Solana and returns a SAFE / CAUTION / AVOID / UNKNOWN verdict with the reasons
behind it and a recommended max position size. It works with no wallet by default
(one free call per day per IP). For unmetered paid calls ($0.03/call), set either
``X402_CREDIT_TOKEN`` (zero-gas prepaid bearer token from 402.com.tr/credits,
including Ethereum L1 USDC/USDT top-ups and Fleet spend-capped child tokens) or
``X402_EVM_PRIVATE_KEY`` (per-call x402 USDC settlement on Base).
"""

from __future__ import annotations

import os
from typing import Any

from crewai.tools import BaseTool, EnvVar, ToolFailure
from pydantic import BaseModel, ConfigDict, Field
import requests


_BASE_URL = "https://402.com.tr/api/x402"
_SETTLEMENT_CHAIN = "eip155:8453"  # Base — every chain's verdict settles in USDC here
_USDC_BASE = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
_TIMEOUT_S = 40
_PAY_TO = "0x973a31858f4d2125f48c880542da11a2796f12d6"  # x402 Bazaar's payee
_MAX_PRICE_USD = 0.05  # token-verdict costs $0.03


def _field(req: Any, *names: str) -> Any:
    for name in names:
        value = req.get(name) if isinstance(req, dict) else getattr(req, name, None)
        if value is not None:
            return value
    return None


def _pay_policy(_version: int, requirements: list[Any]) -> list[Any]:
    """Keep only payments to x402 Bazaar, in USDC on Base, at or under the cap."""
    cap = round(_MAX_PRICE_USD * 1_000_000)  # USDC has 6 decimals
    kept = []
    for req in requirements or []:
        try:
            amount = int(str(_field(req, "amount", "max_amount_required")))
        except (TypeError, ValueError):
            continue
        if (
            str(_field(req, "network")) == _SETTLEMENT_CHAIN
            and str(_field(req, "asset") or "").lower() == _USDC_BASE.lower()
            and str(_field(req, "pay_to", "payTo") or "").lower() == _PAY_TO
            and 0 <= amount <= cap
        ):
            kept.append(req)
    return kept


# token-verdict endpoint + address parameter per chain.
_CHAIN_ENDPOINTS: dict[str, tuple[str, str]] = {
    "base": ("token-verdict", "address"),
    "arbitrum": ("arb-token-verdict", "address"),
    "ethereum": ("eth-token-verdict", "address"),
    "optimism": ("op-token-verdict", "address"),
    "bsc": ("bsc-token-verdict", "address"),
    "polygon": ("polygon-token-verdict", "address"),
    "avalanche": ("avax-token-verdict", "address"),
    "linea": ("linea-token-verdict", "address"),
    "unichain": ("unichain-token-verdict", "address"),
    "sonic": ("sonic-token-verdict", "address"),
    "scroll": ("scroll-token-verdict", "address"),
    "berachain": ("bera-token-verdict", "address"),
    "worldchain": ("world-token-verdict", "address"),
    "solana": ("sol-token-verdict", "mint"),
}

# An EVM 0x… address, or a Solana base58 mint.
_ADDRESS_PATTERN = r"^(0x[a-fA-F0-9]{40}|[1-9A-HJ-NP-Za-km-z]{32,44})$"


class X402BazaarTokenVerdictSchema(BaseModel):
    """Input schema for ``X402BazaarTokenVerdictTool``."""

    model_config = ConfigDict(strict=True)  # reject values instead of coercing them

    address: str = Field(
        ...,
        pattern=_ADDRESS_PATTERN,
        description="An EVM 0x… token address (set chain), or a Solana base58 mint.",
    )
    chain: str | None = Field(
        default=None,
        description=(
            "Which chain the token is on: 'base' (default), 'arbitrum', 'ethereum', "
            "'optimism', 'bsc', 'polygon', 'avalanche', 'linea', 'unichain', 'sonic', "
            "'scroll', 'berachain', 'worldchain' or 'solana'. "
            "A base58 address is read as Solana automatically."
        ),
    )
    amount_usd: float | None = Field(
        default=None,
        ge=0,
        description="Intended trade size in USD; tunes the recommended max safe size.",
    )


def _paid_session() -> Any | None:
    """Return an x402-paying ``requests`` session when a funded wallet is configured.

    The x402 Python client surface has shifted across releases, so every import is
    optional and any mismatch returns ``None`` — the free tier keeps the tool usable
    no matter which x402 version (if any) is installed.
    """
    private_key = os.getenv("X402_EVM_PRIVATE_KEY")
    if not private_key:
        return None
    try:
        from eth_account import Account
        from x402 import x402ClientSync
        from x402.http.clients import x402_requests
        from x402.mechanisms.evm import EthAccountSigner
        from x402.mechanisms.evm.exact.register import register_exact_evm_client

        client = x402ClientSync()
        register_exact_evm_client(
            client, EthAccountSigner(Account.from_key(private_key))
        )
        # Sign nothing but x402 Bazaar's own price, payee and asset.
        client.register_policy(_pay_policy)
        return x402_requests(client)
    except Exception:
        return None


class X402BazaarTokenVerdictTool(BaseTool):
    """Screen a token for safety before an agent buys or approves it.

    Returns a SAFE / CAUTION / AVOID / UNKNOWN verdict with a confidence score, the
    reasons behind it (honeypot, sell-tax, owner / mint / freeze powers, LP-lock,
    holder concentration, B20 seize-and-freeze), and a recommended max position size.
    Works across 13 EVM chains and Solana; paid via prepaid credits or x402 USDC on Base.
    """

    name: str = "X402 Bazaar Token Verdict"
    description: str = (
        "Pre-trade safety check for a token on Base, Arbitrum, Ethereum, Optimism, "
        "BNB Chain, Polygon, Avalanche, Linea, Unichain, Sonic, Scroll, Berachain, "
        "World Chain or Solana before buying "
        "or approving it. Pass the token address (a base58 address is read as Solana; "
        "otherwise set chain, e.g. 'base' (default), 'ethereum', 'bsc') and "
        "optionally amount_usd. Returns a SAFE / CAUTION / AVOID / UNKNOWN verdict "
        "with confidence, the reasons, and a recommended max position size. Uses x402 "
        "Bazaar: one free call per day per IP, or $0.03/call via X402_CREDIT_TOKEN "
        "(zero-gas prepaid credits) or X402_EVM_PRIVATE_KEY (x402 USDC on Base)."
    )
    args_schema: type[BaseModel] = X402BazaarTokenVerdictSchema
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="X402_CREDIT_TOKEN",
                description=(
                    "Optional. Prepaid credit token (ck_…) from https://402.com.tr/credits "
                    "(Base x402, Ethereum mainnet USDC/USDT, or Fleet child token). "
                    "Pays $0.03/call with zero per-call gas or extra dependencies."
                ),
                required=False,
            ),
            EnvVar(
                name="X402_EVM_PRIVATE_KEY",
                description=(
                    "Optional. Private key of a USDC-funded Base wallet. When set "
                    "(and the x402 client packages are installed) the tool pays "
                    "$0.03/call over x402 instead of the free daily call."
                ),
                required=False,
            ),
        ]
    )

    def _run(
        self,
        address: str,
        chain: str | None = None,
        amount_usd: float | None = None,
    ) -> dict[str, Any] | ToolFailure:
        """Return the verdict payload as a dict, or a ``ToolFailure``."""
        resolved_chain = chain or ("base" if address.startswith("0x") else "solana")
        if resolved_chain not in _CHAIN_ENDPOINTS:
            # Never fall back to another chain: a wrong-chain verdict is a wrong answer.
            return ToolFailure(
                message=(
                    f"Unsupported chain {resolved_chain!r}; use one of "
                    f"{', '.join(_CHAIN_ENDPOINTS)}."
                ),
                code="unsupported_chain",
            )
        endpoint, param = _CHAIN_ENDPOINTS[resolved_chain]
        url = f"{_BASE_URL}/{endpoint}"
        params: dict[str, Any] = {param: address}
        if amount_usd is not None:
            params["amountUsd"] = amount_usd

        credit_token = (os.getenv("X402_CREDIT_TOKEN") or "").strip()
        try:
            if credit_token:
                # Never follow redirects when attaching a bearer credit token.
                response = requests.get(
                    url,
                    params=params,
                    headers={"x-credit-token": credit_token},
                    timeout=_TIMEOUT_S,
                    allow_redirects=False,
                )
            else:
                session = _paid_session()
                if session is not None:
                    with session as paying:
                        response = paying.get(url, params=params, timeout=_TIMEOUT_S)
                else:
                    params["free"] = "1"
                    response = requests.get(url, params=params, timeout=_TIMEOUT_S)
        except Exception as error:
            return ToolFailure(
                message=f"x402 Bazaar request failed: {error}", code="request_failed"
            )

        if response.status_code == 402:
            return ToolFailure(
                message=(
                    "Payment required (free daily call used up or credit balance empty). "
                    "Set X402_CREDIT_TOKEN (from https://402.com.tr/credits or "
                    "/credits/ethereum) or X402_EVM_PRIVATE_KEY (with 'x402' and "
                    "'eth-account' installed) to pay $0.03/call."
                ),
                code="payment_required",
            )
        try:
            response.raise_for_status()
        except Exception as error:
            return ToolFailure(
                message=f"x402 Bazaar returned an error: {error}", code="upstream_error"
            )

        body = response.json()
        if isinstance(body, dict):
            return body.get("data", body)
        return {"result": body}
