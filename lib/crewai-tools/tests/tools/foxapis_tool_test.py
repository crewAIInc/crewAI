import json
from unittest.mock import MagicMock, patch

import pytest
import requests as requests_lib

from crewai_tools import (
    FoxAPIsEnrichPersonTool,
    FoxAPIsExecutiveChangesTool,
    FoxAPIsFindEmailTool,
    FoxAPIsFormDTool,
    FoxAPIsLayoffsTool,
)

REQUEST = "crewai_tools.tools.foxapis_tool.foxapis_tool.requests.request"


def _response(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock(spec=requests_lib.Response)
    resp.status_code = status_code
    resp.ok = status_code < 400
    resp.text = json.dumps(payload)
    resp.json.return_value = payload
    return resp


@pytest.fixture(autouse=True)
def _api_key(monkeypatch):
    monkeypatch.setenv("FOXAPIS_API_KEY", "demo-key")


def test_find_email_posts_body_with_bearer_key():
    with patch(REQUEST, return_value=_response({"email": "a@example.com"})) as req:
        out = FoxAPIsFindEmailTool().run(website="example.com")
    assert json.loads(out) == {"email": "a@example.com"}
    args, kwargs = req.call_args
    assert args == ("POST", "https://api.foxapis.com/v1/find_email")
    assert kwargs["json"] == {"website": "example.com"}
    assert kwargs["headers"]["Authorization"] == "Bearer demo-key"


def test_enrich_person_sends_light_mode_and_drops_unset_fields():
    with patch(REQUEST, return_value=_response({"ok": True})) as req:
        FoxAPIsEnrichPersonTool().run(name="Ada Lovelace", company="Analytical")
    assert req.call_args.kwargs["json"] == {
        "name": "Ada Lovelace",
        "company": "Analytical",
        "mode": "light",
    }


def test_form_d_uses_query_string_and_skips_empty_filters():
    with patch(REQUEST, return_value=_response({"records": []})) as req:
        FoxAPIsFormDTool().run(state="CA", amount_min=1000000)
    args, kwargs = req.call_args
    assert args == ("GET", "https://api.foxapis.com/v1/raises/form-d/list")
    assert kwargs["params"] == {"state": "CA", "amount_min": 1000000, "limit": 10}


def test_layoffs_query():
    with patch(REQUEST, return_value=_response({"records": []})) as req:
        FoxAPIsLayoffsTool().run(company="Acme", limit=3)
    assert req.call_args.args[1] == "https://api.foxapis.com/v1/layoffs/list"
    assert req.call_args.kwargs["params"] == {"company": "Acme", "limit": 3}


def test_executive_changes_body():
    with patch(REQUEST, return_value=_response({"filings": []})) as req:
        FoxAPIsExecutiveChangesTool().run(company="Acme")
    assert req.call_args.args[1] == "https://api.foxapis.com/v1/executive_changes"
    assert req.call_args.kwargs["json"] == {"company": "Acme", "page_size": 10}


def test_api_error_is_raised_with_status():
    with patch(REQUEST, return_value=_response({"detail": "no credits"}, 402)):
        with pytest.raises(RuntimeError, match="402"):
            FoxAPIsFormDTool().run()


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("FOXAPIS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FOXAPIS_API_KEY"):
        FoxAPIsLayoffsTool().run()


def test_key_can_be_passed_directly(monkeypatch):
    monkeypatch.delenv("FOXAPIS_API_KEY", raising=False)
    with patch(REQUEST, return_value=_response({})) as req:
        FoxAPIsLayoffsTool(api_key="direct").run()
    assert req.call_args.kwargs["headers"]["Authorization"] == "Bearer direct"
