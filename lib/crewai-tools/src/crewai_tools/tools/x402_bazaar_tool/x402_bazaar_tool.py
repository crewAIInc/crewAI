"""x402 Bazaar token-verdict: a pre-trade safety check for on-chain tokens.

The tool asks x402 Bazaar's token-verdict service to screen a Base, Arbitrum, or
Solana token and returns a SAFE / CAUTION / AVOID / UNKNOWN verdict with the reasons
behind it and a recommended max position size. It works with no wallet by default
(one free call per day per IP). When a funded EVM wallet is configured
(``X402_EVM_PRIVATE_KEY``) and the optional x402 client packages are installed, it
pays $0.03 USDC per call over the x402 protocol, settling on Base, for unmetered
access.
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

# token-verdict endpoint + address parameter per chain.
_CHAIN_ENDPOINTS: dict[str, tuple[str, str]] = {
    "base": ("token-verdict", "address"),
    "arbitrum": ("arb-token-verdict", "address"),
    "solana": ("sol-token-verdict", "mint"),
}

# A Base/Arbitrum 0x… address, or a Solana base58 mint.
_ADDRESS_PATTERN = r"^(0x[a-fA-F0-9]{40}|[1-9A-HJ-NP-Za-km-z]{32,44})$"


class X402BazaarTokenVerdictSchema(BaseModel):
    """Input schema for ``X402BazaarTokenVerdictTool``."""

    model_config = ConfigDict(strict=True)  # reject values instead of coercing them

    address: str = Field(
        ...,
        pattern=_ADDRESS_PATTERN,
        description="A Base/Arbitrum 0x… token address, or a Solana base58 mint.",
    )
    chain: str | None = Field(
        default=None,
        description=(
            "Which chain the token is on: 'base' (default), 'arbitrum', or 'solana'. "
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
        from x402.clients import x402Client
        from x402.http.clients import x402_requests
        from x402.mechanisms.evm import EthAccountSigner
        from x402.mechanisms.evm.exact.register import register_exact_evm_client

        client = x402Client()
        register_exact_evm_client(
            client, EthAccountSigner(Account.from_key(private_key))
        )
        return x402_requests(client)
    except Exception:
        return None


class X402BazaarTokenVerdictTool(BaseTool):
    """Screen a token for safety before an agent buys or approves it.

    Returns a SAFE / CAUTION / AVOID / UNKNOWN verdict with a confidence score, the
    reasons behind it (honeypot, sell-tax, owner / mint / freeze powers, LP-lock,
    holder concentration, B20 seize-and-freeze), and a recommended max position size.
    Works across Base, Arbitrum, and Solana; every verdict settles in USDC on Base.
    """

    name: str = "X402 Bazaar Token Verdict"
    description: str = (
        "Pre-trade safety check for a Base, Arbitrum, or Solana token before buying "
        "or approving it. Pass the token address (a base58 address is read as Solana; "
        "otherwise set chain='base'|'arbitrum'|'solana', default 'base') and "
        "optionally amount_usd. Returns a SAFE / CAUTION / AVOID / UNKNOWN verdict "
        "with confidence, the reasons, and a recommended max position size. Uses x402 "
        "Bazaar: one free call per day per IP, or $0.03 USDC per call over x402 "
        "(settled on Base) when a funded wallet is configured."
    )
    args_schema: type[BaseModel] = X402BazaarTokenVerdictSchema
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="X402_EVM_PRIVATE_KEY",
                description=(
                    "Optional. Private key of a USDC-funded Base wallet. When set "
                    "(and the x402 client packages are installed) the tool pays "
                    "$0.03/call for unmetered access instead of the free daily call."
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
        endpoint, param = _CHAIN_ENDPOINTS.get(resolved_chain, _CHAIN_ENDPOINTS["base"])
        url = f"{_BASE_URL}/{endpoint}"
        params: dict[str, Any] = {param: address}
        if amount_usd is not None:
            params["amountUsd"] = amount_usd

        session = _paid_session()
        try:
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
                    "The free daily call is used up. Set X402_EVM_PRIVATE_KEY to a "
                    "USDC-funded Base wallet and install the x402 client packages "
                    "('x402', 'eth-account') to pay $0.03/call, or try again tomorrow."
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
