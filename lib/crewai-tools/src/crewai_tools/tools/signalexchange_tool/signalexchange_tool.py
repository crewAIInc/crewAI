"""Counterparty/token pre-payment checks via SignalExchange (x402, Base USDC).

SignalExchange sells completed due diligence and per-request intelligence to
agents with no API key or account: a $49 evidence-graded due-diligence report
($29 30-day monitoring watch, $69 bundle) ordered in direct USDC, plus
pay-per-request checks paid over the x402 protocol (HTTP 402) in USDC on
Base -- safe-to-transact $0.02, token verdict $0.005, OFAC sanctions batch
$0.01, wallet activity $0.01.

Payment model: requests are paid from the end user's own wallet, never a key
embedded in this code. Without ``SIGNALEXCHANGE_PRIVATE_KEY`` the tool spends
$0 and returns the live HTTP 402 terms so the agent can pay them with its own
x402 wallet. With a dedicated low-balance Base wallet key in that variable
and the optional x402 client installed (``pip install "x402[requests,evm]"
eth-account``), the live 402 challenge is verified (Base USDC, cheapest
option) and payment is refused above ``SIGNALEXCHANGE_MAX_PRICE_USDC``
(default 0.25) before anything is signed. The $49 report order is never
auto-paid: ``check="due_diligence"`` returns the exact order steps for a
deliberate buyer action. Failed (non-2xx) requests are not charged.
"""

from __future__ import annotations

import json
import os
from typing import Any, Literal

import requests
from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field

BASE_URL = "https://signalexchange.onrender.com"
_HEADERS = {"User-Agent": "crewai-tools/signalexchange (+x402)"}
_BASE_NETWORKS = {"eip155:8453", "base", "base-mainnet"}
_DUE_DILIGENCE_PLANS = {"report": 49, "watch": 29, "bundle": 69}
_DUE_DILIGENCE_PAY_TO = "0x2E97409112Fee700B9EDD3C4F75Ea1eB369e7273"

# check -> (path, list price, required argument name)
_CHECKS: dict[str, tuple[str, str, str]] = {
    "safe_to_transact": ("/v1/safe-to-transact", "$0.02", "name"),
    "token_verdict": ("/v1/token-verdict", "$0.005", "address"),
    "sanctions_batch": ("/v1/sanctions-batch", "$0.01", "names"),
    "wallet_activity": ("/v1/wallet-activity", "$0.01", "address"),
}


def _max_price_usdc() -> float:
    try:
        return float(os.environ.get("SIGNALEXCHANGE_MAX_PRICE_USDC", "0.25"))
    except ValueError:
        return 0.25


def _cheapest_base_option_usdc(challenge_text: str) -> float | None:
    """Cheapest Base option in a 402 challenge, in USDC, or None.

    Handles x402 v2 (``amount``, CAIP-2 network) and v1
    (``maxAmountRequired``, named network); amounts are atomic USDC (6 dp).
    """
    try:
        accepts = json.loads(challenge_text).get("accepts") or []
    except (ValueError, AttributeError):
        return None
    prices: list[float] = []
    for option in accepts:
        if not isinstance(option, dict):
            continue
        if str(option.get("network", "")).lower() not in _BASE_NETWORKS:
            continue
        try:
            prices.append(int(option.get("amount", option.get("maxAmountRequired"))) / 1_000_000)
        except (TypeError, ValueError):
            continue
    return min(prices) if prices else None


def _paying_session(private_key: str) -> Any:
    """A requests session that pays x402 402s from the user's own key."""
    from eth_account import Account

    account = Account.from_key(private_key)
    try:  # x402 >= 2.0: pip install "x402[requests,evm]"
        from x402 import x402ClientSync
        from x402.http.clients import x402_requests
        from x402.mechanisms.evm import EthAccountSigner
        from x402.mechanisms.evm.exact.register import register_exact_evm_client

        client = x402ClientSync()
        register_exact_evm_client(client, EthAccountSigner(account))
        return x402_requests(client)
    except ImportError:
        from x402.clients.requests import x402_requests  # x402 v1

        return x402_requests(account)


def _due_diligence(plan: str) -> str:
    price = _DUE_DILIGENCE_PLANS.get(plan)
    if price is None:
        return (
            f"Unknown plan {plan!r}. Plans: report $49, watch $29 (30-day "
            "monitoring, prepaid renewal, no auto-charge), bundle $69. "
            f"Order: {BASE_URL}/due-diligence"
        )
    return (
        f"SignalExchange completed due-diligence '{plan}' plan: ${price} USDC "
        "on Base, no account. This call spent $0 and placed no order.\n"
        f"1. Send {price} USDC on Base to {_DUE_DILIGENCE_PAY_TO}.\n"
        f"2. GET {BASE_URL}/orders/challenge?txHash=<tx>&plan={plan} for the "
        "exact signing message.\n"
        f"3. POST {BASE_URL}/orders with JSON {{txHash, plan, subject_type, "
        "subject, chain, signature, timestamp}}; signature is the payer "
        "wallet's EIP-191 signature of 'SignalExchange order <txHash> "
        f"{plan} <timestamp>' (ms, within 24h).\n"
        "4. Receive a signed report URL immediately (HTML + JSON, "
        "PROCEED / REVIEW / DO_NOT_PAY verdict, source links, explicit "
        "limitations). Subjects: token/wallet (0x or Solana), counterparty "
        "(legal name), website (hostname/URL). Chains: base, ethereum, "
        "arbitrum, polygon, bnb, solana.\n"
        f"Details/free sample shapes: {BASE_URL}/due-diligence and "
        f"{BASE_URL}/sample. Evidence-based assessment, not investment "
        "advice or a compliance determination."
    )


class SignalExchangeToolSchema(BaseModel):
    """Input schema for SignalExchangeTool."""

    check: Literal[
        "safe_to_transact",
        "token_verdict",
        "sanctions_batch",
        "wallet_activity",
        "due_diligence",
    ] = Field(
        ...,
        description=(
            "Which check to run: safe_to_transact (counterparty verdict "
            "before paying an unfamiliar company, $0.02), token_verdict "
            "(Base token safety verdict, $0.005), sanctions_batch (OFAC SDN "
            "screening, $0.01), wallet_activity ($0.01), or due_diligence "
            "(free: $49 report / $29 watch / $69 bundle order steps)."
        ),
    )
    name: str | None = Field(
        default=None, description="Company legal name for safe_to_transact."
    )
    address: str | None = Field(
        default=None,
        description="Base 0x token or wallet address for token_verdict / wallet_activity.",
    )
    names: str | None = Field(
        default=None,
        description="Up to 10 comma-separated names for sanctions_batch.",
    )
    plan: str = Field(
        default="report",
        description="Due-diligence plan: report ($49), watch ($29), or bundle ($69).",
    )


class SignalExchangeTool(BaseTool):
    """Pre-payment counterparty/token checks and $49 due-diligence ordering.

    Run ``safe_to_transact`` (plus ``wallet_activity`` when an address is
    known: a $0.03/run payee-check) before a first payment to an unfamiliar
    counterparty, ``token_verdict`` before buying or integrating a Base
    token, and ``sanctions_batch`` to screen name lists. For a decision-grade
    evidence pack on a high-value first transaction, ``due_diligence``
    returns the $49 completed-report order path. No API key; per-request
    checks are paid in USDC on Base via x402 from the user's own wallet
    (spend-capped), or returned as unpaid 402 terms when no wallet is set.
    """

    name: str = "SignalExchange Counterparty & Token Check"
    description: str = (
        "Check a counterparty or token before paying: safe-to-transact "
        "verdict (LEI + OFAC + federal awards, $0.02), Base token safety "
        "verdict ($0.005), batch OFAC sanctions screening ($0.01), wallet "
        "activity ($0.01), paid per request in USDC on Base via x402 with "
        "no API key and a spend cap; or get the free order steps for the "
        "completed $49 due-diligence report ($29 watch / $69 bundle). "
        "Use before a first payment to an unfamiliar company, wallet, or token."
    )
    args_schema: type[BaseModel] = SignalExchangeToolSchema
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="SIGNALEXCHANGE_PRIVATE_KEY",
                description=(
                    "Optional dedicated low-balance Base wallet key to "
                    "auto-pay x402 checks; without it the tool returns the "
                    "live 402 terms and spends $0"
                ),
                required=False,
            ),
            EnvVar(
                name="SIGNALEXCHANGE_MAX_PRICE_USDC",
                description="Per-request auto-pay spend cap in USDC (default 0.25)",
                required=False,
            ),
        ]
    )

    def _run(
        self,
        check: str,
        name: str | None = None,
        address: str | None = None,
        names: str | None = None,
        plan: str = "report",
    ) -> str:
        """Run one check; return data, 402 terms, or due-diligence steps."""
        if check == "due_diligence":
            return _due_diligence(plan)
        spec = _CHECKS.get(check)
        if spec is None:
            return f"Unknown check {check!r}. Valid: {sorted(_CHECKS)} and 'due_diligence'."
        path, price, param = spec
        value = {"name": name, "address": address, "names": names}[param]
        if not value:
            return f"check={check!r} requires the {param!r} argument. No payment was made."
        url = f"{BASE_URL}{path}"
        try:
            unpaid = requests.get(
                url, params={param: value}, headers=_HEADERS, timeout=30
            )
        except requests.RequestException as exc:
            return f"SignalExchange request failed (no payment made): {exc}"
        if unpaid.status_code != 402:
            return unpaid.text

        terms = unpaid.text
        key = os.environ.get("SIGNALEXCHANGE_PRIVATE_KEY")
        if not key:
            return (
                f"Payment required ({price} USDC on Base via x402, no API "
                "key). No payment was made. To auto-pay, set "
                "SIGNALEXCHANGE_PRIVATE_KEY to your own dedicated "
                'low-balance Base wallet and install: pip install '
                '"x402[requests,evm]" eth-account. Or pay these live 402 '
                f"terms with your agent's x402 wallet:\n{terms}"
            )

        # Spend guard: verify the live challenge before signing anything.
        live_price = _cheapest_base_option_usdc(terms)
        cap = _max_price_usdc()
        if live_price is None:
            return (
                "Refusing to auto-pay: could not verify a Base USDC price "
                f"in the 402 challenge. No payment was made. Terms:\n{terms}"
            )
        if live_price > cap:
            return (
                f"Refusing to auto-pay: live price ${live_price:g} USDC "
                f"exceeds SIGNALEXCHANGE_MAX_PRICE_USDC=${cap:g}. No "
                "payment was made. Raise the cap explicitly if intended."
            )
        try:
            session = _paying_session(key)
        except Exception as exc:  # x402/eth-account missing or bad key format
            return (
                f"Payment client unavailable ({exc.__class__.__name__}). No "
                'payment was made. Install: pip install '
                f'"x402[requests,evm]" eth-account, or pay these 402 terms '
                f"yourself:\n{terms}"
            )
        try:
            paid = session.get(
                url, params={param: value}, headers=_HEADERS, timeout=30
            )
            if paid.status_code == 402:
                return (
                    "Payment was attempted but the endpoint still returned "
                    f"402 (check wallet USDC balance on Base). Terms:\n{paid.text}"
                )
            return paid.text
        except Exception as exc:
            return f"Paid request failed ({exc.__class__.__name__}: {exc})"
        finally:
            close = getattr(session, "close", None)
            if callable(close):
                close()
