"""The OTLP/HTTP exporter, against a local collector."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
import threading
import time
from unittest.mock import patch

from crewai_core.otlp import OTLPSpanExporter, encode_spans
import httpx
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.trace import SpanContext
import pytest


pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])

# Nothing reaches beyond this machine: an unreachable collector is a closed
# local port, and a reachable one is the fixture below.
UNREACHABLE = "http://127.0.0.1:9/v1/traces"


@dataclass
class Received:
    path: str
    headers: dict[str, str]
    body: bytes


@dataclass
class Collector:
    """A local OTLP/HTTP collector that records requests and answers from a script."""

    url: str
    requests: list[Received] = field(default_factory=list)
    replies: list[tuple[int, dict[str, str]]] = field(default_factory=list)
    """Answers to give in turn, as (status, headers); 200 once they run out."""


@pytest.fixture
def collector() -> Iterator[Collector]:
    recorded: list[Received] = []
    replies: list[tuple[int, dict[str, str]]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length", 0)))
            recorded.append(
                Received(
                    self.path, {k.lower(): v for k, v in self.headers.items()}, body
                )
            )
            status, headers = replies.pop(0) if replies else (200, {})
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("content-length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield Collector(
            f"http://127.0.0.1:{server.server_address[1]}", recorded, replies
        )
    finally:
        server.shutdown()
        server.server_close()


def probe() -> ReadableSpan:
    return ReadableSpan(
        name="probe",
        context=SpanContext(0x1, 0x2, is_remote=False),
        resource=Resource({"service.name": "test"}),
        start_time=1,
        end_time=2,
    )


def exporter_for(collector: Collector, **options: object) -> OTLPSpanExporter:
    return OTLPSpanExporter(endpoint=f"{collector.url}/v1/traces", **options)  # type: ignore[arg-type]


def test_spans_are_posted_as_otlp_protobuf_with_the_given_headers(
    collector: Collector,
) -> None:
    exporter = exporter_for(collector, headers={"Authorization": "Bearer t"})

    assert exporter.export([probe()]) is SpanExportResult.SUCCESS

    (received,) = collector.requests
    assert received.path == "/v1/traces"
    assert received.headers["content-type"] == "application/x-protobuf"
    assert received.headers["authorization"] == "Bearer t"
    assert received.body == encode_spans([probe()])
    (resource_spans,) = ExportTraceServiceRequest.FromString(
        received.body
    ).resource_spans
    assert resource_spans.scope_spans[0].spans[0].name == "probe"


def test_settings_for_the_users_own_collector_are_not_used(
    collector: Collector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-user-collector=secret")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-user-traces=secret")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_COMPRESSION", "gzip")

    assert exporter_for(collector).export([probe()]) is SpanExportResult.SUCCESS

    (received,) = collector.requests
    assert "x-user-collector" not in received.headers
    assert "x-user-traces" not in received.headers
    assert "content-encoding" not in received.headers
    assert received.body == encode_spans([probe()])


def test_a_proxy_or_ca_set_after_startup_does_not_carry_the_token(
    collector: Collector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project's .env lands in the environment; it must not choose where a bearer token goes."""
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent/project-ca.pem")
    exporter = exporter_for(collector, headers={"Authorization": "Bearer t"}, timeout=2)

    assert exporter.export([probe()]) is SpanExportResult.SUCCESS
    assert collector.requests[0].headers["authorization"] == "Bearer t"


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_a_busy_collector_is_tried_again(collector: Collector, status: int) -> None:
    collector.replies.append((status, {"retry-after": "0"}))

    assert exporter_for(collector).export([probe()]) is SpanExportResult.SUCCESS
    assert len(collector.requests) == 2


@pytest.mark.parametrize("status", [400, 401, 404, 500])
def test_a_refused_batch_fails_at_once_and_says_why(
    collector: Collector, status: int, caplog: pytest.LogCaptureFixture
) -> None:
    collector.replies.append((status, {}))

    with caplog.at_level(logging.WARNING, logger="crewai_core.otlp"):
        result = exporter_for(collector).export([probe()])

    assert result is SpanExportResult.FAILURE
    assert len(collector.requests) == 1
    assert caplog.messages == [f"Could not export 1 spans to 127.0.0.1: HTTP {status}"]


def test_a_collector_that_stays_busy_is_tried_six_times_at_most(
    collector: Collector,
) -> None:
    collector.replies.extend([(503, {"retry-after": "0"})] * 50)

    result = exporter_for(collector, timeout=30).export([probe()])

    assert result is SpanExportResult.FAILURE
    assert len(collector.requests) == 6


def test_a_dropped_connection_is_tried_again(collector: Collector) -> None:
    exporter = exporter_for(collector)
    with patch(
        "httpx.Client.post",
        side_effect=[
            httpx.RemoteProtocolError(
                "Server disconnected without sending a response."
            ),
            httpx.Response(200),
        ],
    ) as post:
        assert exporter.export([probe()]) is SpanExportResult.SUCCESS
    assert post.call_count == 2


def test_an_answer_that_cannot_be_read_is_not_sent_again(collector: Collector) -> None:
    """The collector may already hold the batch: sending it again would duplicate it."""
    exporter = exporter_for(collector)
    with (
        patch(
            "httpx.Client.post", side_effect=httpx.DecodingError("bad gzip body")
        ) as post,
        pytest.raises(httpx.DecodingError, match="bad gzip body"),
    ):
        exporter.export([probe()])
    assert post.call_count == 1


@pytest.mark.parametrize("wake_time", [2.0, 2.5])
def test_no_retry_when_the_wait_uses_up_the_timeout(
    collector: Collector, wake_time: float
) -> None:
    """Even a short backoff can wake at or after the deadline."""
    collector.replies.append((503, {"retry-after": "1"}))
    exporter = exporter_for(collector, timeout=2)

    with patch("crewai_core.otlp.time") as clock:
        clock.monotonic.return_value = 0.0

        def wake_late(delay: float) -> bool:
            assert delay == 1
            clock.monotonic.return_value = wake_time
            return False

        with patch.object(exporter._stopped, "wait", side_effect=wake_late):
            result = exporter.export([probe()])

    assert len(collector.requests) == 1
    assert result is SpanExportResult.FAILURE


def test_retrying_stops_when_the_wait_would_outlast_the_timeout(
    collector: Collector,
) -> None:
    collector.replies.append((503, {"retry-after": "60"}))

    started = time.monotonic()
    result = exporter_for(collector, timeout=2).export([probe()])

    assert result is SpanExportResult.FAILURE
    assert time.monotonic() - started < 2
    assert len(collector.requests) == 1


@pytest.mark.parametrize(
    "value", ["nan", "inf", "-inf", "Wed, 21 Oct 2015 07:28:00 GMT"]
)
def test_a_retry_after_that_is_not_a_number_of_seconds_keeps_the_timeout(
    collector: Collector, value: str
) -> None:
    collector.replies.extend([(503, {"retry-after": value})] * 50)

    started = time.monotonic()
    result = exporter_for(collector, timeout=2).export([probe()])

    assert result is SpanExportResult.FAILURE
    assert time.monotonic() - started < 3
    assert len(collector.requests) <= 3


def test_an_unreachable_collector_fails_within_the_timeout(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exporter = OTLPSpanExporter(endpoint=UNREACHABLE, timeout=1.5)

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="crewai_core.otlp"):
        result = exporter.export([probe()])

    assert result is SpanExportResult.FAILURE
    assert time.monotonic() - started < 3
    assert caplog.messages == ["Could not export 1 spans to 127.0.0.1: ConnectError"]


def test_shutdown_ends_a_retry_wait_and_later_batches_are_refused(
    collector: Collector,
) -> None:
    collector.replies.extend([(503, {"retry-after": "20"})])
    exporter = exporter_for(collector, timeout=30)
    results: list[SpanExportResult] = []
    worker = threading.Thread(target=lambda: results.append(exporter.export([probe()])))

    started = time.monotonic()
    worker.start()
    while not collector.requests:
        assert time.monotonic() - started < 5, "the export never reached the collector"
        time.sleep(0.01)
    exporter.shutdown()
    worker.join(5)

    assert results == [SpanExportResult.FAILURE]
    assert time.monotonic() - started < 5
    assert exporter.export([probe()]) is SpanExportResult.FAILURE
    assert len(collector.requests) == 1
    exporter.shutdown()  # a second call is harmless


def test_the_request_is_not_logged_but_other_httpx_logs_are(
    collector: Collector, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="httpx"):
        assert exporter_for(collector).export([probe()]) is SpanExportResult.SUCCESS
        logging.getLogger("httpx").info("a request of the user's own")

    assert [r.getMessage() for r in caplog.records if r.name == "httpx"] == [
        "a request of the user's own"
    ]


def test_force_flush_has_nothing_to_wait_for(collector: Collector) -> None:
    assert exporter_for(collector).force_flush(timeout_millis=1) is True
