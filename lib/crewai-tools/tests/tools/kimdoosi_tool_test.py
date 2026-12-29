"""Tests for Kim Doosi tools. Network is mocked; sample-first defaults."""

import json
from unittest.mock import patch

from crewai_tools.tools.kimdoosi_tool.kimdoosi_tool import (
    KimDoosiKrRiskTool,
    KimDoosiReadTool,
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
    try:
        call_api("nope", sample=True)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
