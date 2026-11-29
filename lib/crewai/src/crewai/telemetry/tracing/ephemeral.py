"""Keep unauthenticated execution spans local until explicit upload consent."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os
from threading import Lock
import time

from crewai_core.eval_handshake import run_awaited_by_evaluation
from crewai_core.user_data import _recorded_trace_yes, update_user_data
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExportResult,
    SpanExporter,
)

from crewai.events.listeners.tracing.utils import (
    prompt_user_for_trace_viewing,
    tracing_asked_for,
)
from crewai.telemetry.telemetry import Telemetry
from crewai.telemetry.tracing.grants import (
    GrantSpanExporter,
    TraceGrantClient,
    TraceGrantError,
)
from crewai.telemetry.tracing.session import TraceSession


logger = logging.getLogger(__name__)

_trace_consent: ContextVar[Callable[[], bool | None] | None] = ContextVar(
    "crewai_trace_consent", default=None
)


@contextmanager
def trace_consent(callback: Callable[[], bool | None]) -> Iterator[None]:
    """Choose how executions in this context ask permission to share traces.

    The callback runs once after a successful execution has finished, or after
    a failed one that ``crewai eval`` started to grade. It receives no trace
    data and must return ``True`` to authorize uploading. This lets hosts such as the terminal UI present their own consent prompt.
    It returns ``None`` when nobody answered (the host closed before asking):
    nothing is uploaded, and a first run records no answer.
    """
    token = _trace_consent.set(callback)
    try:
        yield
    finally:
        _trace_consent.reset(token)


def _positive_limit(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        # Malformed values use the same warning and fallback as nonpositive ones.
        pass
    logger.warning("Invalid %s; using default limit %d", name, default)
    return default


class EphemeralSpanBuffer(SpanExporter):
    """Retain recent spans within count and encoded OTLP byte limits.

    Defaults are 1,000 spans and 8 MiB, configurable with
    ``CREWAI_EPHEMERAL_TRACE_MAX_SPANS`` and ``CREWAI_EPHEMERAL_TRACE_MAX_BYTES``.
    Invalid or nonpositive limits warn and fall back to these defaults.
    Overflow evicts the oldest spans; an individually oversized span is dropped.
    Nothing leaves the process through ``export``.
    """

    def __init__(self) -> None:
        self._max_spans = _positive_limit("CREWAI_EPHEMERAL_TRACE_MAX_SPANS", 1000)
        self._max_bytes = _positive_limit("CREWAI_EPHEMERAL_TRACE_MAX_BYTES", 8388608)
        self._spans: deque[tuple[ReadableSpan, int]] = deque()
        self._size = 0
        self._dropped = 0
        self._closed = False
        self._lock = Lock()
        self._consent = _trace_consent.get()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            if self._closed:
                return SpanExportResult.FAILURE
            for span in spans:
                size = encode_spans([span]).ByteSize()
                if size > self._max_bytes:
                    self._dropped += 1
                    continue
                while self._spans and (
                    len(self._spans) >= self._max_spans
                    or self._size + size > self._max_bytes
                ):
                    _, removed_size = self._spans.popleft()
                    self._size -= removed_size
                    self._dropped += 1
                self._spans.append((span, size))
                self._size += size
        return SpanExportResult.SUCCESS

    def share(self, execution_uuid: str, *, first_time: bool = False) -> None:
        """Ask once, then obtain a grant and use the shared OTLP exporter."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            buffered = [span for span, _ in self._spans]
            self._spans.clear()
            self._size = 0
        try:
            if self._dropped:
                logger.warning(
                    "Ephemeral trace buffer dropped %d spans at its configured limits",
                    self._dropped,
                )
            if not buffered:
                return
            # A host's consent callback stays authoritative — it is policy, and
            # an embedder may answer no for reasons of its own. What it replaces
            # is the PROMPT, and a prompt is what a user who turned tracing on
            # has already answered: CREWAI_TRACING_ENABLED, or tracing=True, is
            # the yes. (A callback that opens its own prompt — the TUI's modal —
            # asks `tracing_asked_for()` for itself.) So is a yes the person
            # gave and this account recorded (`crewai traces enable`), with or
            # without a screen: it is how a coding agent turns traces on.
            consent = self._consent or _trace_consent.get()
            approved: bool | None
            if consent is not None:
                approved = consent()
            elif tracing_asked_for():
                approved = True
            elif _recorded_trace_yes():
                approved = True
                Telemetry().feature_usage_span("tracing:recorded_yes_upload")
            else:
                approved = prompt_user_for_trace_viewing(sharing=True)
            if first_time and approved is not None:
                update_user_data(
                    {
                        "first_execution_done": True,
                        "trace_consent": approved is True,
                        "trace_consent_asked": True,
                        "trace_consent_asked_at": time.time(),
                    }
                )
            if approved is not True:
                logger.info("Ephemeral trace discarded without uploading")
                return
            client = TraceGrantClient(None)
            grant = client.create(execution_uuid)
            exporter = GrantSpanExporter(client, grant)
            try:
                if exporter.export(buffered) != SpanExportResult.SUCCESS:
                    logger.warning("Ephemeral trace export failed; buffer discarded")
                    Telemetry().feature_usage_span("tracing:export_failed")
            finally:
                exporter.shutdown()
            if (
                not self._dropped
            ):  # a truncated trace is not recorded: the grader could not read it whole
                exporter.record_export()
        except TraceGrantError as error:
            logger.warning(
                "Ephemeral trace grant failed (HTTP %s); buffer discarded",
                error.status_code,
            )
            Telemetry().feature_usage_span(f"tracing:grant_failed:{error.reason}")
        except Exception as error:
            # Do not log prompts, credentials, or server response bodies.
            logger.warning("Ephemeral trace sharing failed (%s)", type(error).__name__)
            Telemetry().feature_usage_span(
                f"tracing:share_failed:{type(error).__name__}"
            )
        finally:
            buffered.clear()
            self.shutdown()

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._spans.clear()
            self._size = 0


@contextmanager
def ephemeral_tracing(
    execution_uuid: str, *, first_time: bool = False
) -> Iterator[TraceSession]:
    """Own buffering and consent; activation can change between deferred turns."""
    buffer = EphemeralSpanBuffer()
    session = TraceSession(execution_uuid, processors=[SimpleSpanProcessor(buffer)])

    def share() -> None:
        if session.finish_spans() and session.flush():
            buffer.share(execution_uuid, first_time=first_time)

    failed = False
    try:
        yield session
    except Exception:
        failed = True
        # A failed run is shared only when `crewai eval` started it: the grade
        # is read off its trace, and running the command was the request to
        # share it, as a logged-in failed run already is. Any other failed run,
        # and a run stopped by Ctrl-C or cancellation, is discarded.
        if run_awaited_by_evaluation():
            _logged_instead(share, "Trace of a failed run was not shared")
        raise
    else:
        share()
    finally:
        buffer.shutdown()
        if failed:
            _logged_instead(
                session.shutdown, "Trace of a failed run did not shut down cleanly"
            )
        else:
            session.shutdown()


def _logged_instead(step: Callable[[], object], what: str) -> None:
    """Run STEP of finishing a failed run's trace, logging what it raises.

    The run's own error is what its caller must see; a trace that cannot be
    finished, flushed or shut down must never be raised in its place.
    """
    try:
        step()
    except Exception as error:
        logger.warning("%s (%s)", what, type(error).__name__)
