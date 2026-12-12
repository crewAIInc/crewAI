from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from crewai_tools.tools.oursmeme_tool.oursmeme_tool import OursMemeTool


MOCK_ACCOUNT = "0x1111111111111111111111111111111111111111"
MOCK_MARKET = "0xd1b0c9a30d23c7abfb1e88dfa5a9cf31e12a6ba2"


def _mock_post_response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


def test_list_markets_oi_fee_hint() -> None:
    tool = OursMemeTool(base_url="https://devapi.ours.meme")
    api_body = {
        "code": 0,
        "data": {
            "total": 2,
            "markets": [
                {"sym": "BTC1", "under": "BTC", "longPct": 22.0, "address": MOCK_MARKET},
                {"sym": "XAU1", "under": "XAU", "longPct": 81.0, "address": MOCK_MARKET},
            ],
        },
    }

    with patch("requests.post", return_value=_mock_post_response(api_body)):
        raw = tool._run(action="list_markets", under="BTC", limit=5)

    parsed = json.loads(raw)
    assert parsed["total"] == 2
    assert parsed["markets"][0]["oi_fee_hint"]["minority_open_side"] == "long"
    assert parsed["markets"][0]["oi_fee_hint"]["minority_open_fee_bps"] == 2.0
    assert parsed["markets"][1]["oi_fee_hint"]["minority_open_side"] == "short"


def test_build_open_position_calldata() -> None:
    tool = OursMemeTool(
        base_url="https://devapi.ours.meme",
        default_account=MOCK_ACCOUNT,
    )
    api_body = {
        "code": 0,
        "data": {
            "summary": "Open long BTC",
            "steps": [
                {
                    "step": 1,
                    "chainId": 97,
                    "to": MOCK_MARKET,
                    "data": "0xac9650d8",
                    "value": "2190000000000000",
                    "maxGasPriceWei": "500000000",
                }
            ],
        },
    }

    with patch("requests.post", return_value=_mock_post_response(api_body)) as mock_post:
        raw = tool._run(
            action="build_open_position",
            market=MOCK_MARKET,
            side="long",
            collateral_usdc=50.0,
            leverage=5.0,
        )

    parsed = json.loads(raw)
    assert len(parsed["steps"]) == 1
    assert mock_post.call_args.kwargs["json"]["account"] == MOCK_ACCOUNT


def test_missing_parameter_guards() -> None:
    tool = OursMemeTool()
    assert "error" in json.loads(tool._run(action="get_market_quote"))
    assert "error" in json.loads(tool._run(action="get_account"))
    assert "error" in json.loads(
        tool._run(action="build_deposit_lp", account=MOCK_ACCOUNT, market=MOCK_MARKET)
    )
