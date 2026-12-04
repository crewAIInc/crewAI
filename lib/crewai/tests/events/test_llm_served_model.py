"""Regression: ``LLMCallCompletedEvent`` must carry the provider-reported
(served) model, not just the requested one (#9941).

When a provider reroutes, aliases a version, or serves a replacement, the
reply's ``model`` differs from the requested model. The event previously
published only the requested model (``event.model``), so a listener could
not record which model actually answered. The fix adds ``served_model``
to the event and wires it through every LiteLLM-path emit site in
``crewai.llm.LLM``.
"""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.llm_events import LLMCallCompletedEvent, LLMCallType
from crewai.llm import LLM
from crewai.llms._finish_reason_utils import extract_served_model


REQUESTED = "openai/requested-model-A"
SERVED = "served-model-B"


@pytest.fixture
def mock_emit():
    with patch.object(crewai_event_bus, "emit") as mock:
        yield mock


@pytest.fixture
def no_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-no-value")


def _completed_event(mock_emit) -> LLMCallCompletedEvent:
    matches = [
        call.kwargs["event"]
        for call in mock_emit.call_args_list
        if isinstance(call.kwargs.get("event"), LLMCallCompletedEvent)
    ]
    assert len(matches) == 1, f"expected one completed event, got {len(matches)}"
    return matches[0]


class TestLLMCallCompletedEventServedModel:
    def test_accepts_string_value(self):
        event = LLMCallCompletedEvent(
            response="hi",
            call_type=LLMCallType.LLM_CALL,
            call_id="call-1",
            served_model="served-model-B",
        )
        assert event.served_model == "served-model-B"

    def test_defaults_to_none(self):
        event = LLMCallCompletedEvent(
            response="hi",
            call_type=LLMCallType.LLM_CALL,
            call_id="call-1",
        )
        assert event.served_model is None

    @pytest.mark.parametrize(
        "value",
        [MagicMock(), 42, 1.5, ["served-model-B"], {"model": "served-model-B"}, object()],
    )
    def test_coerces_non_string_to_none(self, value):
        event = LLMCallCompletedEvent(
            response="hi",
            call_type=LLMCallType.LLM_CALL,
            call_id="call-1",
            served_model=value,
        )
        assert event.served_model is None


class TestExtractServedModelHelper:
    @pytest.mark.parametrize(
        "response, expected",
        [
            (SimpleNamespace(model="served-model-B"), "served-model-B"),
            ({"model": "served-model-B"}, "served-model-B"),
            (SimpleNamespace(), None),
            ({}, None),
            (SimpleNamespace(model=None), None),
            ({"model": None}, None),
            (SimpleNamespace(model=42), None),
            ({"model": MagicMock()}, None),
            (None, None),
            (42, None),
            ("string", None),
        ],
    )
    def test_extracts_or_coerces(self, response: Any, expected: str | None) -> None:
        assert extract_served_model(response) == expected

    def test_never_raises(self):
        assert extract_served_model(object()) is None


class TestLLMExtractServedModel:
    def test_object_shape(self):
        assert (
            LLM._extract_served_model(SimpleNamespace(model="served-model-B"))
            == "served-model-B"
        )

    def test_dict_shape(self):
        assert (
            LLM._extract_served_model({"model": "served-model-B"})
            == "served-model-B"
        )

    def test_missing_returns_none(self):
        assert LLM._extract_served_model(SimpleNamespace()) is None
        assert LLM._extract_served_model({}) is None

    def test_non_string_coerced_to_none(self):
        assert LLM._extract_served_model(SimpleNamespace(model=MagicMock())) is None

    def test_never_raises_on_unexpected_input(self):
        assert LLM._extract_served_model(None) is None
        assert LLM._extract_served_model(42) is None
        assert LLM._extract_served_model("string") is None


class TestHandleEmitCallEventsPassesServedModel:
    def test_passes_through_to_event(self, mock_emit, no_api_key):
        llm = LLM(model="gpt-4o-mini", is_litellm=True)

        llm._handle_emit_call_events(
            response="hi",
            call_type=LLMCallType.LLM_CALL,
            served_model="served-model-B",
        )

        event = mock_emit.call_args[1]["event"]
        assert isinstance(event, LLMCallCompletedEvent)
        assert event.model == "gpt-4o-mini"
        assert event.served_model == "served-model-B"

    def test_omitted_defaults_to_none(self, mock_emit, no_api_key):
        llm = LLM(model="gpt-4o-mini", is_litellm=True)

        llm._handle_emit_call_events(
            response="hi",
            call_type=LLMCallType.LLM_CALL,
        )

        event = mock_emit.call_args[1]["event"]
        assert event.served_model is None


def _text_response() -> Any:
    from litellm import ModelResponse

    return ModelResponse(
        id="chatcmpl-served-1",
        model=SERVED,
        choices=[
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Bern"},
            }
        ],
        usage={"prompt_tokens": 17, "completion_tokens": 3, "total_tokens": 20},
    )


class TestNonStreamingServedModel:
    def test_sync_litellm_response_model_reaches_event(self, mock_emit, no_api_key):
        llm = LLM(model=REQUESTED, is_litellm=True)

        with patch(
            "crewai.llm.litellm.completion",
            return_value=_text_response(),
        ):
            result = llm.call("Capital of Switzerland, one word.")

        assert result == "Bern"
        event = _completed_event(mock_emit)
        assert event.model == REQUESTED
        assert event.served_model == SERVED
        assert event.finish_reason == "stop"
        assert event.response_id == "chatcmpl-served-1"

    @pytest.mark.asyncio
    async def test_async_litellm_response_model_reaches_event(
        self, mock_emit, no_api_key
    ):
        llm = LLM(model=REQUESTED, is_litellm=True)

        with patch(
            "crewai.llm.litellm.acompletion",
            new=AsyncMock(return_value=_text_response()),
        ):
            result = await llm.acall("Capital of Switzerland, one word.")

        assert result == "Bern"
        event = _completed_event(mock_emit)
        assert event.model == REQUESTED
        assert event.served_model == SERVED


def _dict_stream_chunks() -> list[dict[str, Any]]:
    return [
        {
            "id": "chatcmpl-stream-1",
            "model": SERVED,
            "choices": [{"delta": {"content": "Bern"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream-1",
            "model": SERVED,
            "choices": [{"delta": {"content": ""}, "finish_reason": "stop"}],
        },
        # LiteLLM's include_usage tail: empty choices, usage only. It
        # carries a different model here to pin first-wins capture.
        {
            "id": "chatcmpl-stream-1",
            "model": "served-model-C",
            "choices": [],
            "usage": {"prompt_tokens": 17, "completion_tokens": 3, "total_tokens": 20},
        },
    ]


class TestStreamingServedModel:
    def test_sync_dict_chunks_first_model_wins(self, mock_emit, no_api_key):
        llm = LLM(model=REQUESTED, is_litellm=True, stream=True)

        with patch(
            "crewai.llm.litellm.completion",
            return_value=iter(_dict_stream_chunks()),
        ):
            result = llm.call("Capital of Switzerland, one word.")

        assert result == "Bern"
        event = _completed_event(mock_emit)
        assert event.model == REQUESTED
        assert event.served_model == SERVED

    @pytest.mark.asyncio
    async def test_async_dict_chunks_first_model_wins(self, mock_emit, no_api_key):
        llm = LLM(model=REQUESTED, is_litellm=True, stream=True)

        async def _aiter():
            for chunk in _dict_stream_chunks():
                yield chunk

        async def _acompletion(*_args, **_kwargs):
            return _aiter()

        with patch("crewai.llm.litellm.acompletion", side_effect=_acompletion):
            result = await llm.acall("Capital of Switzerland, one word.")

        assert result == "Bern"
        event = _completed_event(mock_emit)
        assert event.model == REQUESTED
        assert event.served_model == SERVED


class TestLocalhostStubEndToEnd:
    """The issue's own repro (#9941), adapted: a local HTTP server plays
    an OpenAI-compatible provider answering with a different model than
    requested. Direct ``llm.call`` exercises the same LiteLLM emit path
    as a full Crew kickoff, without the agent/task overhead.
    """

    # The suite runs with --block-network; this test needs a real
    # localhost connection to its own stub server.
    @pytest.mark.block_network(allowed_hosts=["127.0.0.1"])
    def test_stub_served_model_reaches_event(self, mock_emit, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "local-stub-no-value")
        monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
        # The sandbox sets egress-proxy env vars (incl. bracketed-IPv6
        # NO_PROXY entries) that httpx chokes on while constructing its
        # client — before any request is made. The stub is localhost-only,
        # so clear them for this test; CI has no such vars.
        for var in (
            "http_proxy",
            "https_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "all_proxy",
            "ALL_PROXY",
            "no_proxy",
            "NO_PROXY",
        ):
            monkeypatch.delenv(var, raising=False)

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # noqa: ARG002
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.dumps(
                    {
                        "id": "chatcmpl-stub",
                        "object": "chat.completion",
                        "created": 0,
                        "model": SERVED,
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "Bern",
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 17,
                            "completion_tokens": 3,
                            "total_tokens": 20,
                        },
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
            llm = LLM(
                model=REQUESTED,
                is_litellm=True,
                api_base=base_url,
                api_key="local-stub-no-value",
            )
            result = llm.call("Capital of Switzerland, one word.")
        finally:
            server.shutdown()
            server.server_close()

        assert result == "Bern"
        event = _completed_event(mock_emit)
        assert event.model == REQUESTED
        assert event.served_model == SERVED
