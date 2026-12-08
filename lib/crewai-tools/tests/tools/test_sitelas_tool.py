from unittest.mock import MagicMock, patch

from crewai.tools.tool_failure import ToolFailure
import pytest
import requests

from crewai_tools.tools.sitelas_tool import sitelas_tool as module
from crewai_tools.tools.sitelas_tool.sitelas_tool import (
    SitelasAskAssistantTool,
    SitelasCreateSiteTool,
    SitelasGetRequestTool,
    SitelasListSitesTool,
    SitelasListSubmissionsTool,
    SitelasListTemplatesTool,
)


BASE = "https://sitelas.test"


def response(status: int = 200, body=None) -> MagicMock:
    res = MagicMock()
    res.status_code = status
    res.reason = "Error" if status >= 400 else "OK"
    res.json.return_value = body
    return res


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("SITELAS_API_KEY", "stl_pat_test")
    monkeypatch.setenv("SITELAS_BASE_URL", BASE)


def test_list_sites_sends_the_key():
    with patch.object(module.requests, "request", return_value=response(200, [{"id": "s1"}])) as req:
        assert SitelasListSitesTool().run() == [{"id": "s1"}]
    method, url = req.call_args.args
    assert (method, url) == ("GET", f"{BASE}/api/v1/sites")
    assert req.call_args.kwargs["headers"]["Authorization"] == "Bearer stl_pat_test"


def test_list_templates():
    with patch.object(module.requests, "request", return_value=response(200, [{"slug": "soffit"}])):
        assert SitelasListTemplatesTool().run() == [{"slug": "soffit"}]


def test_create_site_body():
    with patch.object(module.requests, "request", return_value=response(201, {"id": "s2"})) as req:
        out = SitelasCreateSiteTool().run(template="soffit", name="Acme Roofing", subdomain="acme-roof")
    assert out == {"id": "s2"}
    assert req.call_args.kwargs["json"] == {"template": "soffit", "name": "Acme Roofing", "subdomain": "acme-roof"}


def test_create_site_leaves_out_an_empty_subdomain():
    with patch.object(module.requests, "request", return_value=response(201, {"id": "s2"})) as req:
        SitelasCreateSiteTool().run(template="soffit", name="Acme")
    assert req.call_args.kwargs["json"] == {"template": "soffit", "name": "Acme"}


def test_ask_assistant_polls_until_done(monkeypatch):
    monkeypatch.setattr(module, "_POLL_SECONDS", 0)
    replies = [
        response(200, {"id": "t1", "status": "working"}),
        response(200, {"id": "t1", "status": "working"}),
        response(200, {"id": "t1", "status": "completed", "awaiting_approval": True}),
    ]
    with patch.object(module.requests, "request", side_effect=replies) as req:
        out = SitelasAskAssistantTool().run(
            site_id="s1", instruction="Add opening hours", image_urls=["https://x.test/a.jpg"]
        )
    assert out["status"] == "completed"
    assert out["awaiting_approval"] is True
    first = req.call_args_list[0]
    assert first.args == ("POST", f"{BASE}/api/v1/sites/s1/assistant")
    sent = dict(first.kwargs["json"])
    assert len(sent.pop("request_id")) == 32
    assert sent == {
        "instruction": "Add opening hours",
        "wait": False,
        "image_urls": ["https://x.test/a.jpg"],
    }
    assert req.call_args_list[1].args == ("GET", f"{BASE}/api/v1/assistant/tasks/t1")


def test_ask_assistant_returns_working_after_wait_seconds():
    with patch.object(module.requests, "request", return_value=response(200, {"id": "t1", "status": "working"})) as req:
        out = SitelasAskAssistantTool(wait_seconds=0).run(site_id="s1", instruction="x")
    assert out == {"id": "t1", "status": "working"}
    assert req.call_count == 1


def test_get_request():
    with patch.object(module.requests, "request", return_value=response(200, {"id": "t1", "status": "completed"})) as req:
        assert SitelasGetRequestTool().run(request_id="t1")["status"] == "completed"
    assert req.call_args.args == ("GET", f"{BASE}/api/v1/assistant/tasks/t1")


def test_list_submissions_clamps_limit():
    with patch.object(module.requests, "request", return_value=response(200, [])) as req:
        SitelasListSubmissionsTool().run(site_id="s1", limit=500, form_type="quote")
    assert req.call_args.kwargs["params"] == {"limit": 100, "form_type": "quote"}


def test_api_error_is_a_tool_failure():
    body = {"error": {"code": "daily_limit", "message": "Too many."}}
    with patch.object(module.requests, "request", return_value=response(403, body)):
        out = SitelasCreateSiteTool()._run(template="x", name="y")
    assert isinstance(out, ToolFailure)
    assert (out.code, out.message, out.retryable) == ("daily_limit", "Too many.", False)


def test_rate_limit_is_retryable():
    body = {"error": {"code": "rate_limited", "message": "Slow down."}}
    with patch.object(module.requests, "request", return_value=response(429, body)):
        out = SitelasListSitesTool()._run()
    assert isinstance(out, ToolFailure) and out.retryable


def test_network_error_is_a_retryable_failure():
    with patch.object(module.requests, "request", side_effect=requests.ConnectionError("refused")):
        out = SitelasListSitesTool()._run()
    assert isinstance(out, ToolFailure)
    assert out.code == "network_error" and out.retryable


def test_missing_key_is_a_failure_without_a_request(monkeypatch):
    monkeypatch.delenv("SITELAS_API_KEY")
    with patch.object(module.requests, "request") as req:
        out = SitelasListSitesTool()._run()
    assert isinstance(out, ToolFailure) and out.code == "missing_api_key"
    req.assert_not_called()


def test_explicit_api_key_wins_and_is_not_serialized(monkeypatch):
    monkeypatch.delenv("SITELAS_API_KEY")
    tool = SitelasListSitesTool(api_key="stl_pat_explicit")
    with patch.object(module.requests, "request", return_value=response(200, [])) as req:
        tool._run()
    assert req.call_args.kwargs["headers"]["Authorization"] == "Bearer stl_pat_explicit"
    assert "api_key" not in tool.model_dump()


def test_failed_check_keeps_the_request_id(monkeypatch):
    monkeypatch.setattr(module, "_POLL_SECONDS", 0)
    unavailable = {"error": {"code": "unavailable", "message": "Try again."}}
    replies = [response(200, {"id": "t1", "status": "working"}), response(503, unavailable)]
    with patch.object(module.requests, "request", side_effect=replies):
        out = SitelasAskAssistantTool().run(site_id="s1", instruction="x")
    assert out["id"] == "t1" and out["status"] == "working"
    assert "Do not send it again" in out["note"]


def test_dropped_start_is_retried_with_the_same_request_id():
    replies = [requests.ConnectionError("reset"), response(200, {"id": "t1", "status": "completed"})]
    with patch.object(module.requests, "request", side_effect=replies) as req:
        out = SitelasAskAssistantTool().run(site_id="s1", instruction="x")
    assert out["status"] == "completed"
    ids = {c.kwargs["json"]["request_id"] for c in req.call_args_list}
    assert len(ids) == 1 and req.call_count == 2


def test_refused_start_is_not_retried():
    body = {"error": {"code": "no_credits", "message": "Out of credits."}}
    with patch.object(module.requests, "request", return_value=response(402, body)) as req:
        out = SitelasAskAssistantTool()._run(site_id="s1", instruction="x")
    assert isinstance(out, ToolFailure) and out.code == "no_credits"
    assert req.call_count == 1


def test_unanswered_start_returns_unknown_with_the_request_id():
    unavailable = {"error": {"code": "unavailable", "message": "Try again."}}
    replies = [requests.Timeout("timed out"), response(503, unavailable)]
    with patch.object(module.requests, "request", side_effect=replies) as req:
        out = SitelasAskAssistantTool().run(site_id="s1", instruction="x")
    ids = {c.kwargs["json"]["request_id"] for c in req.call_args_list}
    assert req.call_count == 2 and len(ids) == 1
    assert out["status"] == "unknown" and out["site_id"] == "s1"
    assert out["request_id"] == ids.pop()
    assert out["request_id"] in out["note"]


def test_rate_limited_start_stays_a_failure():
    body = {"error": {"code": "rate_limited", "message": "Slow down."}}
    with patch.object(module.requests, "request", return_value=response(429, body)) as req:
        out = SitelasAskAssistantTool()._run(site_id="s1", instruction="x")
    assert isinstance(out, ToolFailure) and out.code == "rate_limited"
    assert req.call_count == 2


def test_retry_refused_surfaces_that_error():
    body = {"error": {"code": "request_id_reused", "message": "Used."}}
    replies = [requests.ConnectionError("reset"), response(409, body)]
    with patch.object(module.requests, "request", side_effect=replies):
        out = SitelasAskAssistantTool()._run(site_id="s1", instruction="x")
    assert isinstance(out, ToolFailure) and out.code == "request_id_reused"


def test_passed_request_id_is_sent_as_is():
    with patch.object(module.requests, "request", return_value=response(200, {"id": "t1", "status": "completed"})) as req:
        SitelasAskAssistantTool().run(site_id="s1", instruction="x", request_id="abc-123")
    assert req.call_args.kwargs["json"]["request_id"] == "abc-123"
