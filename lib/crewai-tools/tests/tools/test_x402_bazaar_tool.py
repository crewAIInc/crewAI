"""Tests for ``X402BazaarTokenVerdictTool``.

Every call is mocked at ``requests.get`` — no network traffic and no payment.
"""

from unittest.mock import MagicMock, patch

import pytest
import requests
from crewai.tools import ToolFailure

from crewai_tools.tools.x402_bazaar_tool.x402_bazaar_tool import (
    X402BazaarTokenVerdictTool,
)

_MODULE = "crewai_tools.tools.x402_bazaar_tool.x402_bazaar_tool"

# WETH on Base (a 0x… address) and USDC on Solana (a base58 mint).
_BASE_TOKEN = "0x4200000000000000000000000000000000000006"
_SOLANA_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"


def _mock_response(status_code: int = 200, json_data: dict | None = None) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data if json_data is not None else {}
    resp.raise_for_status.return_value = None
    return resp


@pytest.fixture(autouse=True)
def _no_wallet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test on the free tier unless explicitly configured."""
    monkeypatch.delenv("X402_EVM_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("X402_CREDIT_TOKEN", raising=False)


def test_free_tier_success_unwraps_data() -> None:
    verdict = {"verdict": "CAUTION", "confidence": 0.6, "reasons": ["high sell tax"]}
    with patch(f"{_MODULE}.requests.get") as get:
        get.return_value = _mock_response(json_data={"data": verdict})
        result = X402BazaarTokenVerdictTool().run(address=_BASE_TOKEN)

    assert result == verdict
    url, kwargs = get.call_args.args[0], get.call_args.kwargs
    assert url == "https://402.com.tr/api/x402/token-verdict"
    assert kwargs["params"] == {"address": _BASE_TOKEN, "free": "1"}


def test_credit_token_attaches_header_without_free_flag_or_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("X402_CREDIT_TOKEN", "ck_test_token_123")
    verdict = {"verdict": "SAFE", "confidence": "high", "reasons": []}
    with patch(f"{_MODULE}.requests.get") as get:
        get.return_value = _mock_response(json_data={"data": verdict})
        result = X402BazaarTokenVerdictTool().run(address=_BASE_TOKEN, chain="ethereum")

    assert result == verdict
    url, kwargs = get.call_args.args[0], get.call_args.kwargs
    assert url == "https://402.com.tr/api/x402/eth-token-verdict"
    assert kwargs["params"] == {"address": _BASE_TOKEN}
    assert kwargs["headers"] == {"x-credit-token": "ck_test_token_123"}
    assert kwargs["allow_redirects"] is False


def test_base58_address_routes_to_solana() -> None:
    with patch(f"{_MODULE}.requests.get") as get:
        get.return_value = _mock_response(json_data={"verdict": "SAFE"})
        X402BazaarTokenVerdictTool().run(address=_SOLANA_MINT)

    url, kwargs = get.call_args.args[0], get.call_args.kwargs
    assert url.endswith("/sol-token-verdict")
    assert kwargs["params"]["mint"] == _SOLANA_MINT


def test_explicit_arbitrum_chain_and_amount() -> None:
    with patch(f"{_MODULE}.requests.get") as get:
        get.return_value = _mock_response(json_data={"verdict": "SAFE"})
        X402BazaarTokenVerdictTool().run(
            address=_BASE_TOKEN, chain="arbitrum", amount_usd=1000
        )

    url, kwargs = get.call_args.args[0], get.call_args.kwargs
    assert url.endswith("/arb-token-verdict")
    assert kwargs["params"]["amountUsd"] == 1000


@pytest.mark.parametrize(
    ("chain", "endpoint"),
    [
        ("ethereum", "eth-token-verdict"),
        ("bsc", "bsc-token-verdict"),
        ("berachain", "bera-token-verdict"),
        ("worldchain", "world-token-verdict"),
    ],
)
def test_evm_chains_route_to_their_endpoint(chain: str, endpoint: str) -> None:
    with patch(f"{_MODULE}.requests.get") as get:
        get.return_value = _mock_response(json_data={"verdict": "SAFE"})
        X402BazaarTokenVerdictTool().run(address=_BASE_TOKEN, chain=chain)

    assert get.call_args.args[0].endswith(f"/{endpoint}")
    assert get.call_args.kwargs["params"]["address"] == _BASE_TOKEN


def test_unknown_chain_fails_instead_of_falling_back_to_base() -> None:
    with patch(f"{_MODULE}.requests.get") as get:
        result = X402BazaarTokenVerdictTool().run(address=_BASE_TOKEN, chain="gnosis")

    assert isinstance(result, ToolFailure)
    assert result.code == "unsupported_chain"
    get.assert_not_called()


def test_pay_policy_keeps_only_our_price_payee_and_asset() -> None:
    from crewai_tools.tools.x402_bazaar_tool.x402_bazaar_tool import (
        _PAY_TO,
        _USDC_BASE,
        _pay_policy,
    )

    ok = {"network": "eip155:8453", "asset": _USDC_BASE, "pay_to": _PAY_TO, "amount": "30000"}
    too_much = {**ok, "amount": "990000"}
    other_payee = {**ok, "pay_to": "0x" + "99" * 20}
    other_asset = {**ok, "asset": "0x" + "22" * 20}
    other_network = {**ok, "network": "eip155:1"}

    assert _pay_policy(2, [ok, too_much, other_payee, other_asset, other_network]) == [ok]


def test_402_returns_payment_required_failure() -> None:
    with patch(f"{_MODULE}.requests.get") as get:
        get.return_value = _mock_response(status_code=402)
        result = X402BazaarTokenVerdictTool().run(address=_BASE_TOKEN)

    assert isinstance(result, ToolFailure)
    assert result.code == "payment_required"


def test_network_error_returns_request_failed_failure() -> None:
    with patch(f"{_MODULE}.requests.get", side_effect=requests.ConnectionError("down")):
        result = X402BazaarTokenVerdictTool().run(address=_BASE_TOKEN)

    assert isinstance(result, ToolFailure)
    assert result.code == "request_failed"
