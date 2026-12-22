"""Offline tests for SignalExchangeTool. No network, no wallet, spends $0."""

import json
import os
from unittest import mock

from crewai_tools.tools.signalexchange_tool import signalexchange_tool as st
from crewai_tools.tools.signalexchange_tool.signalexchange_tool import (
    SignalExchangeTool,
)

CHALLENGE_V2 = json.dumps(
    {
        "accepts": [
            {
                "scheme": "exact",
                "network": "eip155:8453",
                "amount": "20000",
                "asset": "0xUSDC",
                "payTo": "0xSeller",
            }
        ]
    }
)
CHALLENGE_EXPENSIVE = json.dumps(
    {
        "accepts": [
            {
                "scheme": "exact",
                "network": "eip155:8453",
                "amount": "1000000",
                "asset": "0xUSDC",
                "payTo": "0xSeller",
            }
        ]
    }
)


class FakeResponse:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text


def _tool() -> SignalExchangeTool:
    return SignalExchangeTool()


def test_due_diligence_order_path_spends_nothing() -> None:
    with mock.patch.object(st.requests, "get") as get:
        out = _tool()._run(check="due_diligence", plan="report")
        bundle = _tool()._run(check="due_diligence", plan="bundle")
    get.assert_not_called()  # free instructions, no network, no payment
    assert "$49" in out
    assert "/due-diligence" in out
    assert "/orders/challenge" in out
    assert "spent $0" in out
    assert "$69" in bundle


def test_unpaid_returns_402_terms() -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SIGNALEXCHANGE")}
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(
            st.requests, "get", return_value=FakeResponse(402, CHALLENGE_V2)
        ),
    ):
        out = _tool()._run(check="safe_to_transact", name="Apple Inc")
    assert "Payment required ($0.02" in out
    assert "No payment was made" in out
    assert "eip155:8453" in out


def test_missing_argument_makes_no_request() -> None:
    with mock.patch.object(st.requests, "get") as get:
        out = _tool()._run(check="token_verdict")
    get.assert_not_called()
    assert "requires the 'address' argument" in out


def test_spend_cap_refuses_before_signing() -> None:
    with (
        mock.patch.dict(
            os.environ, {"SIGNALEXCHANGE_PRIVATE_KEY": "not-a-real-key"}
        ),
        mock.patch.object(
            st.requests, "get", return_value=FakeResponse(402, CHALLENGE_EXPENSIVE)
        ),
        mock.patch.object(st, "_paying_session") as paying,
    ):
        out = _tool()._run(check="safe_to_transact", name="Apple Inc")
    paying.assert_not_called()
    assert "Refusing to auto-pay" in out
    assert "exceeds" in out


def test_unverifiable_challenge_refuses() -> None:
    with (
        mock.patch.dict(
            os.environ, {"SIGNALEXCHANGE_PRIVATE_KEY": "not-a-real-key"}
        ),
        mock.patch.object(
            st.requests, "get", return_value=FakeResponse(402, "not json")
        ),
        mock.patch.object(st, "_paying_session") as paying,
    ):
        out = _tool()._run(check="safe_to_transact", name="Apple Inc")
    paying.assert_not_called()
    assert "could not verify" in out


def test_challenge_parser_v1_and_v2() -> None:
    assert st._cheapest_base_option_usdc(CHALLENGE_V2) == 0.02
    v1 = json.dumps(
        {"accepts": [{"network": "base", "maxAmountRequired": "1000"}]}
    )
    assert st._cheapest_base_option_usdc(v1) == 0.001
    other_chain = json.dumps(
        {"accepts": [{"network": "eip155:1", "amount": "1000"}]}
    )
    assert st._cheapest_base_option_usdc(other_chain) is None
