"""Tests for the generated Zapier action tool schema."""

from __future__ import annotations

from typing import Any

import pytest

from crewai_tools.adapters import zapier_adapter


_ACTIONS_RESPONSE: dict[str, Any] = {
    "results": [
        {
            "id": "action-1",
            "description": "Send a message to a channel",
            "meta": {"action_label": "Send Message"},
            "params": {"to": {"description": "Recipient"}},
        }
    ]
}


def _adapter(monkeypatch: pytest.MonkeyPatch) -> zapier_adapter.ZapierActionsAdapter:
    adapter = zapier_adapter.ZapierActionsAdapter(api_key="test-key")
    monkeypatch.setattr(
        adapter, "get_zapier_actions", lambda: _ACTIONS_RESPONSE
    )
    return adapter


def test_instructions_are_optional_in_the_generated_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _adapter(monkeypatch).tools()[0]

    schema = tool.args_schema.model_json_schema()

    assert "instructions" not in schema.get("required", [])


def test_a_call_without_instructions_reaches_the_action_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[dict[str, Any]] = []

    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {"status": "success"}

    def fake_request(method: str, url: str, **kwargs: Any) -> Response:
        sent.append(kwargs["json"])
        return Response()

    monkeypatch.setattr(zapier_adapter.requests, "request", fake_request)
    tool = _adapter(monkeypatch).tools()[0]

    assert tool.run(to="channel-1") == {"status": "success"}

    assert sent == [
        {
            "instructions": "Execute this action with the provided parameters",
            "params": {"to": {"value": "channel-1", "mode": "guess"}},
        }
    ]
