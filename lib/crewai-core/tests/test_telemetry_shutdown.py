"""Process exit must not wait on telemetry retries.

``BatchSpanProcessor.force_flush`` ignores its timeout, so with the collector
unreachable the exit hook used to block for the exporter's whole retry budget.
"""

from __future__ import annotations

from collections.abc import Iterator
import logging
import time
from unittest.mock import patch

from crewai_core.telemetry import SafeOTLPSpanExporter, Telemetry
import httpx
import pytest


UNREACHABLE = "http://127.0.0.1:9/v1/traces"


def _console_records(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]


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
        if telemetry.ready:
            telemetry.provider.shutdown()
        Telemetry._instance = None


def test_exit_hook_stops_waiting_at_the_flush_deadline(
    live_telemetry: Telemetry,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("crewai_core.telemetry.FINAL_FLUSH_SECONDS", 1)
    live_telemetry.provider.get_tracer("test").start_span("probe").end()

    with (
        patch("httpx.Client.post", side_effect=httpx.ConnectError("collector down")),
        caplog.at_level(logging.DEBUG),
    ):
        started = time.monotonic()
        live_telemetry._shutdown()
        elapsed = time.monotonic() - started

    # The exporter's own retry budget is 30s; unbounded, this takes 15s or more.
    assert elapsed < 5
    assert live_telemetry.ready is False
    assert _console_records(caplog) == []


def test_exit_hook_returns_as_soon_as_the_flush_succeeds(
    live_telemetry: Telemetry, caplog: pytest.LogCaptureFixture
) -> None:
    live_telemetry.provider.get_tracer("test").start_span("probe").end()

    with (
        patch("httpx.Client.post", return_value=httpx.Response(200)) as post,
        caplog.at_level(logging.DEBUG),
    ):
        started = time.monotonic()
        live_telemetry._shutdown()
        elapsed = time.monotonic() - started

    assert post.call_count == 1
    assert elapsed < 5  # not the 10s deadline
    assert _console_records(caplog) == []


def test_repeated_exporter_shutdown_is_quiet(caplog: pytest.LogCaptureFixture) -> None:
    exporter = SafeOTLPSpanExporter(endpoint=UNREACHABLE, timeout=1)

    with caplog.at_level(logging.DEBUG):
        exporter.shutdown()
        exporter.shutdown()

    assert caplog.records == []
