"""OTLP/HTTP span export without the OpenTelemetry exporter packages.

Spans are encoded as the OTLP ``ExportTraceServiceRequest`` protobuf, the
bytes OpenTelemetry's ``encode_spans`` produces, and posted with httpx. The
exporter reads no ``OTEL_EXPORTER_OTLP_*`` variables: those configure the
user's own collector, and must never reach crewAI's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import math
import random
import struct
import threading
import time
from typing import Any, Final

import httpx
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult, SpanExporter
from opentelemetry.trace import SpanContext

from crewai_core.plus_api import _machine_transport


logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 502, 503, 504})
MAX_ATTEMPTS: Final[int] = 6
_INT64_MIN: Final[int] = -(2**63)
_INT64_MAX: Final[int] = 2**63 - 1
# SpanFlags bits: whether the context says if it is remote, and that it is.
_HAS_IS_REMOTE: Final[int] = 0x100
_IS_REMOTE: Final[int] = 0x200


class _Posting(threading.local):
    active = False


_POSTING = _Posting()


class _QuietWhilePosting(logging.Filter):
    """httpx logs every request at INFO; a span export is not news to the user."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not _POSTING.active


logging.getLogger("httpx").addFilter(_QuietWhilePosting())


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1  # negative int64 values take ten bytes
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _tag(field: int, wire_type: int) -> bytes:
    return _varint(field << 3 | wire_type)


def _message(field: int, body: bytes) -> bytes:
    """A length-delimited field, written even when empty."""
    return _tag(field, 2) + _varint(len(body)) + body


def _string(field: int, value: str | None) -> bytes:
    return _message(field, value.encode()) if value else b""


def _uint(field: int, value: int | None) -> bytes:
    return _tag(field, 0) + _varint(value) if value else b""


def _fixed64(field: int, value: int | None) -> bytes:
    return _tag(field, 1) + struct.pack("<Q", value) if value else b""


def _any_value(value: Any) -> bytes:
    """An ``AnyValue``: the oneof member is written even when it is a zero."""
    if value is None:
        return b""
    if isinstance(value, bool):
        return _tag(2, 0) + _varint(int(value))
    if isinstance(value, str):
        return _message(1, value.encode())
    # Match OpenTelemetry's _encode_value: accept int (and subclasses such as
    # IntEnum/IntFlag), while letting non-int numbers.Integral scalars (e.g.
    # numpy.int64) fall through and drop per attribute.
    if isinstance(value, int):
        int_value = int(value)
        if not (_INT64_MIN <= int_value <= _INT64_MAX):
            raise ValueError(f"{value} does not fit an int64")
        return _tag(3, 0) + _varint(int_value)
    if isinstance(value, float):
        return _tag(4, 1) + struct.pack("<d", value)
    if isinstance(value, bytes):
        return _message(7, value)
    if isinstance(value, Sequence):
        return _message(5, b"".join(_message(1, _any_value(v)) for v in value))
    if isinstance(value, Mapping):
        return _message(
            6, b"".join(_message(1, _key_value(str(k), v)) for k, v in value.items())
        )
    raise TypeError(f"Invalid type {type(value)} of value {value}")


def _key_value(key: str, value: Any) -> bytes:
    return _string(1, key) + _message(2, _any_value(value))


def _attribute(field: int, key: str, value: Any) -> bytes:
    try:
        return _message(field, _key_value(key, value))
    except (TypeError, ValueError) as error:
        # As OpenTelemetry does: one bad attribute must not lose the span.
        logger.debug("Dropping span attribute %s: %s", key, error)
        return b""


def _attributes(field: int, attributes: Mapping[str, Any] | None) -> bytes:
    return b"".join(_attribute(field, k, v) for k, v in (attributes or {}).items())


def _flags(field: int, context: SpanContext | None) -> bytes:
    flags = _HAS_IS_REMOTE | (_IS_REMOTE if context and context.is_remote else 0)
    return _tag(field, 5) + struct.pack("<I", flags)


def _span(span: ReadableSpan) -> bytes:
    context = span.get_span_context()
    if context is None:
        raise ValueError(f"Span {span.name!r} has no context")
    trace_state = ",".join(f"{k}={v}" for k, v in context.trace_state.items())
    events = b"".join(
        _message(
            11,
            _fixed64(1, event.timestamp)
            + _string(2, event.name)
            + _attributes(3, event.attributes)
            + _uint(4, event.dropped_attributes),
        )
        for event in span.events
    )
    links = b"".join(
        _message(
            13,
            _message(1, link.context.trace_id.to_bytes(16, "big"))
            + _message(2, link.context.span_id.to_bytes(8, "big"))
            + _attributes(4, link.attributes)
            + _uint(5, link.dropped_attributes)
            + _flags(6, link.context),
        )
        for link in span.links
    )
    parent = span.parent
    return (
        _message(1, context.trace_id.to_bytes(16, "big"))
        + _message(2, context.span_id.to_bytes(8, "big"))
        + _string(3, trace_state)
        + (_message(4, parent.span_id.to_bytes(8, "big")) if parent else b"")
        + _string(5, span.name)
        # SpanKind's values start at 0, the protocol's at 1 (0 is unspecified).
        + _uint(6, span.kind.value + 1)
        + _fixed64(7, span.start_time)
        + _fixed64(8, span.end_time)
        + _attributes(9, span.attributes)
        + _uint(10, span.dropped_attributes)
        + events
        + _uint(12, span.dropped_events)
        + links
        + _uint(14, span.dropped_links)
        + _message(
            15,
            _string(2, span.status.description)
            + _uint(3, span.status.status_code.value),
        )
        + _flags(16, parent)
    )


def encode_spans(spans: Sequence[ReadableSpan]) -> bytes:
    """Encode spans as an OTLP ``ExportTraceServiceRequest``.

    Args:
        spans: Finished spans.

    Returns:
        The serialized request, grouped by resource and then by
        instrumentation scope in the order the spans first name them.
    """
    groups: dict[Any, dict[Any, list[bytes]]] = {}
    for span in spans:
        scopes = groups.setdefault(span.resource, {})
        scopes.setdefault(span.instrumentation_scope or None, []).append(_span(span))
    request = b""
    for resource, scopes in groups.items():
        scope_spans = b""
        for scope, encoded in scopes.items():
            scope_message = (
                _string(1, scope.name)
                + _string(2, scope.version)
                + _attributes(3, scope.attributes)
                if scope
                else b""
            )
            scope_spans += _message(
                2,
                _message(1, scope_message)
                + b"".join(_message(2, s) for s in encoded)
                + _string(3, scope.schema_url if scope else None),
            )
        request += _message(
            1,
            _message(1, _attributes(1, resource.attributes))
            + scope_spans
            + _string(3, resource.schema_url),
        )
    return request


class OTLPSpanExporter(SpanExporter):
    """Post spans to an OTLP/HTTP collector as protobuf.

    A request is tried up to six times when the collector cannot be reached
    or answers 429, 502, 503 or 504, while the timeout lasts; ``shutdown``
    ends the wait.
    """

    def __init__(
        self,
        endpoint: str,
        headers: Mapping[str, str] | None = None,
        timeout: float = 10,
    ) -> None:
        """Create an exporter.

        Args:
            endpoint: Full URL of the collector's traces endpoint.
            headers: Headers sent with every request, e.g. authorization.
            timeout: Seconds an export may spend retrying. No retry starts after
                it, and each request's connect, send and read waits are capped at
                what is left; a collector that keeps trickling bytes can still
                hold one request past it.
        """
        self._endpoint = endpoint
        self._timeout = timeout
        # AMP trace export carries a bearer token: like every AMP request, it takes
        # the proxy and CA the process started with, not ones a project's .env set.
        self._client = httpx.Client(
            **_machine_transport(verify=True),
            headers={**(headers or {}), "content-type": "application/x-protobuf"},
        )
        self._stopped = threading.Event()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Send one batch.

        Args:
            spans: The spans to send.

        Returns:
            SUCCESS once the collector accepted the batch, FAILURE otherwise.
        """
        if self._stopped.is_set():
            return SpanExportResult.FAILURE
        body = encode_spans(spans)
        deadline = time.monotonic() + self._timeout
        attempt = 0
        while True:
            try:
                response = self._post(body, deadline - time.monotonic())
            except httpx.TransportError as error:
                reason, backoff = type(error).__name__, None
            else:
                if response.is_success:
                    return SpanExportResult.SUCCESS
                reason, backoff = f"HTTP {response.status_code}", _retry_after(response)
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    self._failed(len(spans), reason)
                    return SpanExportResult.FAILURE
            if backoff is None:
                backoff = 2**attempt * random.uniform(0.8, 1.2)  # noqa: S311 - jitter, not security
            attempt += 1
            if (
                attempt == MAX_ATTEMPTS
                or backoff > deadline - time.monotonic()
                or self._stopped.wait(backoff)
            ):
                self._failed(len(spans), reason)
                return SpanExportResult.FAILURE

    def _post(self, body: bytes, remaining: float) -> httpx.Response:
        _POSTING.active = True
        try:
            return self._client.post(
                self._endpoint, content=body, timeout=max(remaining, 0.001)
            )
        finally:
            _POSTING.active = False

    def _failed(self, count: int, reason: str) -> None:
        host = httpx.URL(self._endpoint).host
        logger.warning("Could not export %d spans to %s: %s", count, host, reason)

    def shutdown(self) -> None:
        """Stop retrying, refuse later batches, and close the connection pool."""
        if self._stopped.is_set():
            return
        self._stopped.set()
        self._client.close()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Nothing is buffered here.

        Args:
            timeout_millis: Unused.

        Returns:
            Always True.
        """
        return True


def _retry_after(response: httpx.Response) -> float | None:
    try:
        seconds = float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None
    # "nan" parses, and would make every deadline check false: retry forever.
    return max(seconds, 0.0) if math.isfinite(seconds) else None
