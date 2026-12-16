import json
import os
from unittest.mock import MagicMock, patch

from crewai_tools.tools.zaptoll_tool.zaptoll_token_verdict_tool import (
    ZapTollTokenVerdictTool,
)
import pytest
import requests


SAMPLE = {
    "object": "token_verdict",
    "address": "JUPyiwrYJFskUPiHa7hkeR8VUtAeFoSYbKedZNsDvCN",
    "chain": "solana",
    "kind": "token",
    "grade": "A",
    "score": 100,
    "verdict": "low risk",
    "confidence": "medium",
    "summary": "Grade A (100/100, low risk) for this token.",
    "reasons": [],
    "positives": ["Mint authority is revoked: no one can create more tokens."],
    "checks": [
        {
            "id": "mint_authority",
            "label": "Mint authority",
            "status": "pass",
            "detail": "Mint authority is revoked.",
            "penalty": 0,
        }
    ],
    "unavailable_checks": ["lp_locked"],
    "market": {"price_usd": 0.18, "liquidity_usd": 2285054, "pair_count": 30},
    "disclaimer": "A risk signal, not financial advice.",
    "credits_charged": 20,
    "balance_credits": 4980,
}


@pytest.fixture(autouse=True)
def zaptoll_env():
    with patch.dict(os.environ, {"ZAPTOLL_API_KEY": "zt_live_test"}, clear=False):
        os.environ.pop("ZAPTOLL_BASE_URL", None)
        yield


def _response(status: int, body: dict | None = None, bad_json: bool = False):
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status
    if bad_json:
        resp.json.side_effect = ValueError("no json")
    else:
        resp.json.return_value = body if body is not None else {}
    return resp


def test_metadata_and_env_vars():
    tool = ZapTollTokenVerdictTool()
    assert tool.name == "ZapToll Token Risk Check"
    assert tool.base_url == "https://api.zaptoll.com/v1/crypto/token-verdict"
    names = {e.name: e.required for e in tool.env_vars}
    assert names == {"ZAPTOLL_API_KEY": True, "ZAPTOLL_BASE_URL": False}


def test_base_url_override():
    with patch.dict(os.environ, {"ZAPTOLL_BASE_URL": "https://proxy.example/"}):
        tool = ZapTollTokenVerdictTool()
    assert tool.base_url == "https://proxy.example/v1/crypto/token-verdict"


@patch("requests.get")
def test_run_returns_summary_and_sends_key(mock_get):
    mock_get.return_value = _response(200, SAMPLE)
    out = json.loads(
        ZapTollTokenVerdictTool()._run(address=SAMPLE["address"], chain="solana")
    )
    assert out["grade"] == "A"
    assert out["score"] == 100
    assert out["unavailable_checks"] == ["lp_locked"]
    assert out["checks"] == [
        {
            "id": "mint_authority",
            "status": "pass",
            "detail": "Mint authority is revoked.",
        }
    ]
    assert out["market"] == {"price_usd": 0.18, "liquidity_usd": 2285054}
    assert out["disclaimer"] == "A risk signal, not financial advice."
    assert "object" not in out

    args, kwargs = mock_get.call_args
    assert args[0] == "https://api.zaptoll.com/v1/crypto/token-verdict"
    assert kwargs["params"] == {"address": SAMPLE["address"], "chain": "solana"}
    assert kwargs["headers"] == {"Authorization": "Bearer zt_live_test"}


@patch("requests.get")
def test_optional_params_omitted(mock_get):
    mock_get.return_value = _response(200, SAMPLE)
    ZapTollTokenVerdictTool()._run(address="0xabc")
    assert mock_get.call_args.kwargs["params"] == {"address": "0xabc"}


@patch("requests.get")
def test_kind_is_forwarded(mock_get):
    mock_get.return_value = _response(200, SAMPLE)
    ZapTollTokenVerdictTool()._run(address="0xabc", chain="base", kind="wallet")
    assert mock_get.call_args.kwargs["params"] == {
        "address": "0xabc",
        "chain": "base",
        "kind": "wallet",
    }


@patch("requests.get")
def test_missing_key_explains_how_to_get_one(mock_get):
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("ZAPTOLL_API_KEY", None)
        msg = ZapTollTokenVerdictTool()._run(address="0xabc")
    assert "ZAPTOLL_API_KEY is not set" in msg
    assert "5,000 credits" in msg
    mock_get.assert_not_called()


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, {}, "rejected the API key"),
        (402, {}, "credits are used up"),
        (
            400,
            {"error": {"message": "That is not a valid Solana address"}},
            "HTTP 400: That is not a valid Solana address",
        ),
        (404, {}, "HTTP 404"),
        (502, {"error": {"message": "Upstream failed"}}, "HTTP 502: Upstream failed"),
    ],
)
@patch("requests.get")
def test_error_statuses(mock_get, status, body, expected):
    mock_get.return_value = _response(status, body)
    assert expected in ZapTollTokenVerdictTool()._run(address="x")


@patch("requests.get")
def test_error_with_non_json_body(mock_get):
    mock_get.return_value = _response(503, bad_json=True)
    assert ZapTollTokenVerdictTool()._run(address="x") == "ZapToll returned HTTP 503"


@patch("requests.get")
def test_invalid_json_on_success(mock_get):
    mock_get.return_value = _response(200, bad_json=True)
    assert "not valid JSON" in ZapTollTokenVerdictTool()._run(address="x")


@patch("requests.get", side_effect=requests.ConnectionError("boom"))
def test_network_failure(_mock_get):
    assert "ZapToll request failed" in ZapTollTokenVerdictTool()._run(address="x")


def test_schema_rejects_unknown_chain():
    from pydantic import ValidationError

    from crewai_tools.tools.zaptoll_tool.zaptoll_token_verdict_tool import (
        ZapTollTokenVerdictToolSchema,
    )

    with pytest.raises(ValidationError):
        ZapTollTokenVerdictToolSchema(address="0xabc", chain="dogechain")
