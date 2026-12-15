from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from crewai_tools.tools.autotouch_tool.autotouch_tool import (
    AutotouchCompanyQueryTool,
    AutotouchLeadQueryTool,
)
import pytest


def _mock_response(status_code: int = 200, payload: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    body = json.dumps(payload or {}).encode("utf-8")
    resp.content = body
    resp.json.return_value = payload or {}
    return resp


def test_rejects_non_https_base_url() -> None:
    with pytest.raises(ValueError, match="https://"):
        AutotouchLeadQueryTool(
            api_key="at_test", base_url="http://app.autotouch.ai/api"
        )


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOTOUCH_API_KEY", raising=False)
    tool = AutotouchLeadQueryTool()
    with pytest.raises(ValueError, match="AUTOTOUCH_API_KEY"):
        tool._run(search="acme.com")


@patch("crewai_tools.tools.autotouch_tool.autotouch_tool.requests.request")
def test_lead_query_search(mock_request: MagicMock) -> None:
    mock_request.return_value = _mock_response(
        200,
        {
            "leads": [{"id": "lead_1", "email": "alex@acme.com"}],
            "has_more": False,
            "total_count": 1,
        },
    )
    tool = AutotouchLeadQueryTool(api_key="at_dummy")
    raw = tool._run(search="acme.com", limit=10)
    parsed = json.loads(raw)
    assert parsed["total_count"] == 1
    assert parsed["leads"][0]["id"] == "lead_1"
    _, kwargs = mock_request.call_args
    assert kwargs["method"] == "POST"
    assert kwargs["url"] == "https://app.autotouch.ai/api/leads/query"
    assert kwargs["allow_redirects"] is False
    assert kwargs["timeout"] == 30


@patch("crewai_tools.tools.autotouch_tool.autotouch_tool.requests.request")
def test_lead_get_by_id_and_path_traversal_guard(mock_request: MagicMock) -> None:
    mock_request.return_value = _mock_response(
        200, {"id": "lead_1", "email": "alex@acme.com"}
    )
    tool = AutotouchLeadQueryTool(api_key="at_dummy")
    parsed = json.loads(tool._run(lead_id="lead_1"))
    assert parsed["id"] == "lead_1"

    with pytest.raises(ValueError, match="Invalid lead_id"):
        tool._run(lead_id="../admin")


@patch("crewai_tools.tools.autotouch_tool.autotouch_tool.requests.request")
def test_company_query_and_get(mock_request: MagicMock) -> None:
    mock_request.return_value = _mock_response(
        200,
        {
            "companies": [{"id": "comp_1", "domain": "acme.com"}],
            "has_more": False,
            "total_count": 1,
        },
    )
    tool = AutotouchCompanyQueryTool(api_key="at_dummy")
    parsed = json.loads(tool._run(search="acme.com", qualified_only=True, limit=5))
    assert parsed["companies"][0]["domain"] == "acme.com"

    mock_request.return_value = _mock_response(
        200, {"id": "comp_1", "name": "Acme Corp"}
    )
    single = json.loads(tool._run(company_id="comp_1"))
    assert single["name"] == "Acme Corp"


@patch("crewai_tools.tools.autotouch_tool.autotouch_tool.requests.request")
def test_api_error_does_not_leak_key(mock_request: MagicMock) -> None:
    mock_request.return_value = _mock_response(401, {"detail": "Invalid API key"})
    tool = AutotouchCompanyQueryTool(api_key="at_super_secret_token")
    with pytest.raises(RuntimeError) as exc_info:
        tool._run(search="acme.com")
    assert "401" in str(exc_info.value)
    assert "at_super_secret_token" not in str(exc_info.value)
