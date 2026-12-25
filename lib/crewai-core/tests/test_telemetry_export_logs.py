"""CrewAI's own telemetry exporter must fail silently.

When the collector is unreachable or refuses a batch, the exporter says so at
WARNING. That output reaches the user's console and reads like a broken run,
so crewAI's telemetry exporter keeps it at DEBUG.
"""

from __future__ import annotations

from collections.abc import Iterator
import logging
import os
import time
from unittest.mock import patch

from crewai_core.otlp import OTLPSpanExporter
from crewai_core.telemetry import SafeOTLPSpanExporter, Telemetry
import httpx
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
import pytest


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])
# A closed local port: connecting fails at once, and nothing leaves the machine.
UNREACHABLE = "http://127.0.0.1:9/v1/traces"


def _finished_span() -> ReadableSpan:
    memory = InMemorySpanExporter()
    # The suite runs with OTEL_SDK_DISABLED=true, which makes a fresh
    # TracerProvider a no-op that records nothing.
    with patch.dict(os.environ, {"OTEL_SDK_DISABLED": "false"}):
        provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    provider.get_tracer("test").start_span("probe").end()
    (span,) = memory.get_finished_spans()
    return span


def _console_records(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]


def test_unreachable_collector_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    exporter = SafeOTLPSpanExporter(endpoint=UNREACHABLE, timeout=1)

    with caplog.at_level(logging.DEBUG):
        result = exporter.export([_finished_span()])

    assert result is SpanExportResult.FAILURE
    assert _console_records(caplog) == []
    assert "Telemetry export of 1 spans failed: ConnectError" in caplog.messages


def test_the_exporter_still_takes_endpoint_and_timeout_by_position() -> None:
    started = time.monotonic()
    result = SafeOTLPSpanExporter(UNREACHABLE, 1).export([_finished_span()])

    assert result is SpanExportResult.FAILURE
    assert time.monotonic() - started < 3  # the 1s timeout, not a default


def test_other_exporters_say_why_they_failed(caplog: pytest.LogCaptureFixture) -> None:
    """Control for the test above: the same failure on a plain exporter does log."""
    exporter = OTLPSpanExporter(endpoint=UNREACHABLE, timeout=1)

    with caplog.at_level(logging.DEBUG):
        result = exporter.export([_finished_span()])

    assert result is SpanExportResult.FAILURE
    assert _console_records(caplog) == [
        "Could not export 1 spans to 127.0.0.1: ConnectError"
    ]


@pytest.fixture
def live_telemetry(monkeypatch: pytest.MonkeyPatch) -> Iterator[Telemetry]:
    """A fresh, enabled Telemetry with its real exporter and no lifecycle hooks."""
    monkeypatch.setattr(Telemetry, "_instance", None)
    monkeypatch.setattr(Telemetry, "_register_shutdown_handlers", lambda self: None)
    for var in (
        "CREWAI_DISABLE_TELEMETRY",
        "CREWAI_DISABLE_TRACKING",
        "OTEL_SDK_DISABLED",
    ):
        monkeypatch.setenv(var, "false")
    telemetry = Telemetry()
    try:
        yield telemetry
    finally:
        telemetry.provider.shutdown()
        Telemetry._instance = None


def test_telemetry_pipeline_is_silent_when_collector_rejects(
    live_telemetry: Telemetry, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        patch("httpx.Client.post", return_value=httpx.Response(400)) as post,
        caplog.at_level(logging.DEBUG),
    ):
        live_telemetry.provider.get_tracer("test").start_span("probe").end()
        assert live_telemetry.provider.force_flush(timeout_millis=10_000)

    assert post.call_count == 1
    assert _console_records(caplog) == []
