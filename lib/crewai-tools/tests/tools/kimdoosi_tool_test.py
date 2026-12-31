"""Tests for Kim Doosi tools. Network is mocked; sample-first defaults."""

import copy
import json
from unittest.mock import patch

import pytest

from crewai_tools.tools.kimdoosi_tool.kimdoosi_tool import (
    PINNED_ASSET,
    PINNED_PAY_TO,
    KimDoosiKrRiskTool,
    KimDoosiReadTool,
    _pinned_requirement,
    call_api,
)


def _fake_get(url, headers=None):
    assert "sample=1" in url
    return 200, json.dumps({"ok": True, "sample": True, "charged": False})


def test_read_tool_sample_first():
    with patch(
        "crewai_tools.tools.kimdoosi_tool.kimdoosi_tool._get", side_effect=_fake_get
    ):
        result = json.loads(KimDoosiReadTool()._run(url="https://example.com"))
    assert result["charged"] is False


def test_kr_risk_tool_sample_first():
    with patch(
        "crewai_tools.tools.kimdoosi_tool.kimdoosi_tool._get", side_effect=_fake_get
    ):
        result = json.loads(KimDoosiKrRiskTool()._run(symbol="BTC"))
    assert result["sample"] is True


def test_unknown_endpoint_rejected():
    with pytest.raises(ValueError, match="unknown endpoint"):
        call_api("nope", sample=True)


def _challenge(**overrides):
    req = {
        "scheme": "exact",
        "network": "eip155:8453",
        "asset": PINNED_ASSET,
        "payTo": PINNED_PAY_TO,
        "amount": "2000",
        "extra": {"name": "USD Coin", "version": "2"},
    }
    req.update(overrides)
    return {"accepts": [req]}


def test_pinned_requirement_accepts_catalog_challenge():
    req, amount = _pinned_requirement(_challenge(), 0.002)
    assert amount == 2000
    assert req["payTo"] == PINNED_PAY_TO


@pytest.mark.parametrize(
    "overrides",
    [
        {"scheme": "upto"},
        {"network": "eip155:1"},
        {"asset": "0x0000000000000000000000000000000000000001"},
        {"payTo": "0x0000000000000000000000000000000000000002"},
        {"extra": {"name": "Other Coin", "version": "2"}},
        {"extra": {"name": "USD Coin", "version": "1"}},
        {"amount": "2001"},  # above the $0.002 cap
        {"amount": "0"},
        {"amount": "2.5"},
        {"amount": "-2000"},
    ],
)
def test_pinned_requirement_rejects_tampered_challenge(overrides):
    challenge = copy.deepcopy(_challenge(**overrides))
    with pytest.raises((RuntimeError, TypeError), match="not signing"):
        _pinned_requirement(challenge, 0.002)
