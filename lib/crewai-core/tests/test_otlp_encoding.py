"""crewAI's span encoder writes the bytes OpenTelemetry's own encoder writes.

The reference is ``opentelemetry-exporter-otlp-proto-common`` from the dev
group: crewai-core no longer depends on it, and the collectors that receive
these bytes (crewAI's telemetry, AMP's tracing) were built against it.
"""

from __future__ import annotations

from crewai_core.otlp import encode_spans
from opentelemetry.attributes import BoundedAttributes
from opentelemetry.exporter.otlp.proto.common.trace_encoder import (
    encode_spans as reference_encode_spans,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import Link, SpanContext, SpanKind, TraceFlags, TraceState
from opentelemetry.trace.status import Status, StatusCode
import pytest


TRACE_ID = 0x0AF7651916CD43DD8448EB211C80319C
RESOURCE = Resource({"service.name": "crewAI-telemetry", "n": 1})
SCOPE = InstrumentationScope("crewai.telemetry", "1.2.3", "https://schema", {"a": "b"})


def context(
    span_id: int, *, remote: bool = False, state: TraceState | None = None
) -> SpanContext:
    return SpanContext(
        TRACE_ID,
        span_id,
        is_remote=remote,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
        trace_state=state,
    )


def span(name: str = "probe", **fields: object) -> ReadableSpan:
    options: dict[str, object] = {
        "context": context(0x1),
        "resource": RESOURCE,
        "instrumentation_scope": SCOPE,
        "start_time": 1_700_000_000_000_000_001,
        "end_time": 1_700_000_000_500_000_000,
    }
    options.update(fields)
    return ReadableSpan(name=name, **options)  # type: ignore[arg-type]


ATTRIBUTE_VALUES = {
    "text": "hello",
    "empty-text": "",
    "non-ascii": "café 日本語 😀",
    "true": True,
    "false": False,
    "zero": 0,
    "negative": -42,
    "int64-max": 2**63 - 1,
    "int64-min": -(2**63),
    "float": 3.25,
    "float-zero": 0.0,
    "negative-float": -1e-300,
    "bytes": b"\x00\xff",
    "strings": ["a", "", "c"],
    "bools": (True, False),
    "ints": [0, 1, -1],
    "floats": [0.5, 0.0],
    "empty-list": [],
    "nested": {"inner": [1, "two", {"deep": None}]},
    "none-in-list": [None, "x"],
}


CASES = {
    "minimal": [span()],
    "every attribute type": [span(attributes=ATTRIBUTE_VALUES)],
    "attributes that cannot be encoded are dropped alone": [
        span(
            attributes={"too-big": 2**64, "ok": "kept", "object": object(), "after": 1}
        )
    ],
    "dropped attribute count": [
        span(
            attributes=BoundedAttributes(maxlen=2, attributes={"a": 1, "b": 2, "c": 3})
        )
    ],
    "local parent": [span(parent=context(0x2))],
    "remote parent": [span(parent=context(0x2, remote=True))],
    "trace state": [
        span(context=context(0x1, state=TraceState([("k", "v"), ("x", "y")])))
    ],
    "events": [
        span(
            events=(
                Event("started", {"step": 1}, timestamp=1_700_000_000_000_000_100),
                Event("", None, timestamp=1_700_000_000_000_000_200),
                Event(
                    "bounded",
                    BoundedAttributes(maxlen=1, attributes={"a": 1, "b": 2}),
                    timestamp=5,
                ),
            )
        )
    ],
    "links": [
        span(
            links=(
                Link(context(0x9), {"why": "follows"}),
                Link(context(0xA, remote=True, state=TraceState([("k", "v")]))),
            )
        )
    ],
    "statuses": [
        span(status=Status(StatusCode.UNSET)),
        span(status=Status(StatusCode.OK)),
        span(status=Status(StatusCode.ERROR, "boom")),
    ],
    "kinds": [span(kind=kind) for kind in SpanKind],
    "empty name": [span(name="")],
    "no scope": [span(instrumentation_scope=None)],
    "resources and scopes grouped in first-seen order": [
        span("a"),
        span("b", resource=Resource({"service.name": "other"}, schema_url="https://r")),
        span("c", instrumentation_scope=InstrumentationScope("other")),
        span("d"),
        span("e", resource=Resource({"service.name": "other"}, schema_url="https://r")),
    ],
    "an empty batch": [],
}


@pytest.mark.parametrize("spans", CASES.values(), ids=CASES.keys())
def test_the_bytes_match_opentelemetrys_encoder(spans: list[ReadableSpan]) -> None:
    assert encode_spans(spans) == reference_encode_spans(spans).SerializeToString()


def test_the_bytes_decode_to_the_spans_that_were_encoded() -> None:
    request = ExportTraceServiceRequest.FromString(
        encode_spans(
            [
                span(
                    parent=context(0x2),
                    attributes={"n": 7},
                    status=Status(StatusCode.ERROR, "boom"),
                )
            ]
        )
    )

    (resource_spans,) = request.resource_spans
    (scope_spans,) = resource_spans.scope_spans
    (decoded,) = scope_spans.spans
    assert {a.key: a.value.string_value for a in resource_spans.resource.attributes}[
        "service.name"
    ] == ("crewAI-telemetry")
    assert scope_spans.scope.name == "crewai.telemetry"
    assert decoded.name == "probe"
    assert decoded.trace_id == TRACE_ID.to_bytes(16, "big")
    assert decoded.parent_span_id == (2).to_bytes(8, "big")
    assert decoded.attributes[0].value.int_value == 7
    assert decoded.status.message == "boom"


def test_int_enum_attributes_encode_as_their_int_value() -> None:
    # Regression: the int64 range check used ``value in range(...)``, which
    # iterates the whole range for int subclasses and hung on IntEnum.
    import enum

    class Priority(enum.IntEnum):
        HIGH = 3
        LOW = -1

    enum_span = span(attributes={"priority": Priority.HIGH, "levels": [Priority.LOW]})
    int_span = span(attributes={"priority": 3, "levels": [-1]})
    assert encode_spans([enum_span]) == encode_spans([int_span])
