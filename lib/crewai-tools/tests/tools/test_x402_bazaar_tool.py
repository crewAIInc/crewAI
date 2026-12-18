"""Tests for ``X402BazaarTokenVerdictTool``.

Every call is mocked at ``requests.get`` — no network traffic and no payment. With
``X402_EVM_PRIVATE_KEY`` unset the tool stays on the free tier, which is the path
these tests exercise.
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
    """Keep every test on the free tier regardless of the host environment."""
    monkeypatch.delenv("X402_EVM_PRIVATE_KEY", raising=False)


def test_free_tier_success_unwraps_data() -> None:
    verdict = {"verdict": "CAUTION", "confidence": 0.6, "reasons": ["high sell tax"]}
    with patch(f"{_MODULE}.requests.get") as get:
        get.return_value = _mock_response(json_data={"data": verdict})
        result = X402BazaarTokenVerdictTool().run(address=_BASE_TOKEN)

    assert result == verdict
    url, kwargs = get.call_args.args[0], get.call_args.kwargs
    assert url == "https://402.com.tr/api/x402/token-verdict"
    assert kwargs["params"] == {"address": _BASE_TOKEN, "free": "1"}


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
