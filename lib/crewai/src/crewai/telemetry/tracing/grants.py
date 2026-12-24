"""Exchange AMP credentials for short-lived, execution-bound collector grants."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cache
from ipaddress import ip_address
import logging
import os
from threading import Lock
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import click
from crewai_core.auth.placeholder import Placeholder
from crewai_core.otlp import encode_spans
from crewai_core.plus_api import PlusAPI
import httpx
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult, SpanExporter
from rich.console import Console
from rich.panel import Panel
from rich.style import Style
from rich.text import Text

from crewai.auth.token import AuthError, UntrustedAmpError, get_auth_token
from crewai.context import get_platform_integration_token
from crewai.events.listeners.tracing import utils as tracing_utils
from crewai.events.listeners.tracing.utils import (
    is_tui_mode,
    should_suppress_tracing_messages,
)
from crewai.telemetry.telemetry import Telemetry
from crewai.telemetry.tracing import gen_ai_shapes, last_run
from crewai.telemetry.tracing.session import MAX_EXPORT_BATCH_SIZE, otlp_exporter


logger = logging.getLogger(__name__)
# Wharf's default encoded OTLP request limit for both OSS grant tiers.
MAX_EXPORT_BODY_BYTES = 3_072_000


_FIT_ATTEMPTS = 16


def _fit_span(span: ReadableSpan, size: int) -> ReadableSpan | None:
    """``span`` with its largest string attributes cut until it fits a request.

    Each attribute is bounded on its own, so only a span carrying many large
    ones gets here. Cutting the largest by the overshoot, with the usual
    ``<attr>.truncated`` / ``<attr>.original_size_bytes`` markers, keeps the
    span (its place in the tree, its timing, its status) where dropping it
    would lose all of it. ``None`` when its strings cannot make it fit — the
    excess is in the resource, the scope or the events.
    """
    attributes = dict(span.attributes or {})
    for _ in range(_FIT_ATTEMPTS):
        overshoot = size - MAX_EXPORT_BODY_BYTES
        if overshoot <= 0:
            return _with_attributes(span, attributes)
        key, value = max(
            (
                (k, v)
                for k, v in attributes.items()
                if isinstance(v, str) and not k.endswith(".truncated")
            ),
            key=lambda item: len(item[1].encode("utf-8")),
            default=(None, None),
        )
        if key is None or value is None:
            return None
        length = len(value.encode("utf-8"))
        target = max(0, length - overshoot - 1024)
        if key.startswith("gen_ai."):
            cut, markers = gen_ai_shapes.truncate_attr(
                value, attr=key, max_bytes=target
            )
        else:
            cut, markers = gen_ai_shapes.truncate_plain(
                value, attr=key, max_bytes=target
            )
        if cut is None:
            cut = ""
        if cut == value:
            return None
        attributes[key] = cut
        # A value already cut keeps the size it had before the first cut.
        markers.pop(f"{key}.original_size_bytes", None)
        attributes.setdefault(f"{key}.original_size_bytes", length)
        attributes.update(markers)
        size = len(encode_spans([_with_attributes(span, attributes)]))
    return None


def _with_attributes(span: ReadableSpan, attributes: dict[str, Any]) -> ReadableSpan:
    return ReadableSpan(
        name=span.name,
        context=span.get_span_context(),
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=span.events,
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class TraceGrantError(Exception):
    """AMP could not authorize tracing; never downgrade a supplied credential."""

    def __init__(
        self, message: str, status_code: int | None = None, reason: str | None = None
    ):
        super().__init__(message)
        self.status_code = status_code
        # A word from a closed list for usage counts, never the message.
        self.reason = reason or f"http_{status_code}"


def tracing_credential() -> str | None:
    """Resolve an explicit PAT, integration credential, or saved CLI login."""
    resolved = resolve_tracing_credential()
    return resolved[1] if resolved else None


def tracing_credential_source() -> str | None:
    """Which credential ``tracing_credential`` sends: ``"pat"``
    (``CREWAI_USER_PAT``), ``"integration"`` (the platform integration token)
    or ``"login"`` (the saved ``crewai login``) — so a refusal can name the one
    that failed instead of sending somebody to refresh another."""
    resolved = resolve_tracing_credential()
    return resolved[0] if resolved else None


@cache
def _warn_once(message: str) -> None:
    """A run resolves its credential more than once; it should say this once."""
    logger.warning(message)


def resolve_tracing_credential() -> tuple[str, str] | None:
    """The credential tracing sends and where it came from, as ``(source,
    token)`` — read once, in the one order both functions above follow.

    A caller that sends the token and may later explain a refusal keeps this
    pair: resolving the source again after the request can name a credential
    AMP never saw (the environment or the context may have changed meanwhile).
    """
    if token := os.getenv("CREWAI_USER_PAT"):
        return "pat", token
    if token := get_platform_integration_token():
        return "integration", token
    try:
        token = get_auth_token()
    except UntrustedAmpError as error:
        _warn_once(str(error))
        return None
    except AuthError:
        return None
    return ("login", token) if token else None


@dataclass(frozen=True)
class TraceGrant:
    token: str = field(repr=False)
    collector_url: str
    execution_uuid: str
    expires_at: datetime
    # Optional for compatibility with AMP versions without the standalone viewer.
    trace_url: str | None = field(default=None, repr=False)


def _trace_viewer_url(value: object, base_url: str) -> str | None:
    """Accept an absolute AMP viewer URL without terminal control characters."""
    if (
        not isinstance(value, str)
        or not value
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value)
    ):
        return None
    try:
        endpoint, base = urlsplit(value), urlsplit(base_url)
        if (
            endpoint.scheme in ("http", "https")
            and endpoint.hostname
            and endpoint.username is None
            and endpoint.password is None
            and (endpoint.scheme, endpoint.hostname, endpoint.port)
            == (base.scheme, base.hostname, base.port)
        ):
            return value
    except ValueError:
        pass
    return None


def _is_local_collector(hostname: str) -> bool:
    hostname = hostname.rstrip(".")
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return True
    try:
        return ip_address(hostname).is_loopback
    except ValueError:
        return False


class TraceGrantClient:
    """Use credentials only with AMP; trace payloads never pass through here.

    Collector grants require HTTPS, except local-development HTTP endpoints
    on localhost, its subdomains, or loopback IP addresses.
    """

    def __init__(self, amp_credential: str | None, *, base_url: str | None = None):
        if amp_credential is not None and not amp_credential.strip():
            raise TraceGrantError(
                "Authenticated tracing requires a nonblank credential", 401
            )
        self._tier = "authenticated" if amp_credential is not None else "ephemeral"
        self._api = PlusAPI(api_key=amp_credential, base_url=base_url)
        if amp_credential is None:
            # Anonymous grants must not carry a saved organization identifier.
            self._api.headers.pop("X-Crewai-Organization-Id", None)

    def create(self, execution_uuid: str) -> TraceGrant:
        execution_uuid = str(UUID(execution_uuid))
        try:
            response = self._api._make_request(
                "POST",
                f"{PlusAPI.TRACING_RESOURCE}/grants",
                # Keep viewer opt-in on renewals as well as the initial grant.
                json={"execution_uuid": execution_uuid, "include_trace_url": True},
                timeout=5,
            )
        except Exception as error:
            raise TraceGrantError(
                f"AMP trace grant request failed ({type(error).__name__})",
                reason=f"network:{type(error).__name__}",
            ) from None
        if response.status_code != 200:
            raise TraceGrantError(
                f"AMP trace grant request failed (HTTP {response.status_code})",
                response.status_code,
            )
        try:
            data = response.json()
            endpoint = urlsplit(data["collector_url"])
            expiry = datetime.fromisoformat(data["expires_at"].replace("Z", "+00:00"))
            if (
                data["tier"] != self._tier
                or str(UUID(data["execution_uuid"])) != execution_uuid
                or not isinstance(data["token"], str)
                or not data["token"].strip()
                or not (
                    endpoint.scheme == "https"
                    or (
                        endpoint.scheme == "http"
                        and _is_local_collector(endpoint.hostname or "")
                    )
                )
                or not endpoint.hostname
                or endpoint.username is not None
                or endpoint.password is not None
                or expiry.tzinfo is None
                or expiry <= datetime.now(timezone.utc)
            ):
                raise ValueError("Invalid grant")
            return TraceGrant(
                data["token"],
                data["collector_url"],
                execution_uuid,
                expiry,
                trace_url=_trace_viewer_url(data.get("trace_url"), self._api.base_url),
            )
        except (KeyError, TypeError, ValueError, AttributeError):
            raise TraceGrantError(
                f"AMP returned an invalid {self._tier} trace grant",
                reason="bad_response",
            ) from None

    def viewer_link(self, execution_uuid: str, trace_url: str | None) -> str | None:
        """The link shown for an exported run: AMP's viewer URL from its grant."""
        return trace_url


class PlaceholderGrantClient(TraceGrantClient):
    """Grants under this machine's temporary AMP account
    (`crewai_core.auth.placeholder`), for a run with no login.

    Nobody is signed in to that account in a browser, so the link shown is a
    one-time sign-in to it that opens the run, or none when AMP mints none.
    """

    def __init__(self, placeholder: Placeholder, base_url: str):
        super().__init__(placeholder.token, base_url=base_url)
        self._api.headers["X-Crewai-Organization-Id"] = placeholder.organization_uuid

    def viewer_link(self, execution_uuid: str, trace_url: str | None) -> str | None:
        try:
            response = self._api._make_request(
                "POST",
                f"{PlusAPI.TRACING_RESOURCE}/sign_in_links",
                json={"execution_uuid": execution_uuid},
                timeout=5,
            )
            body = response.json() if response.status_code == 201 else None
        except (httpx.HTTPError, ValueError) as error:
            logger.info("No trace sign-in link (%s)", type(error).__name__)
            failed = (
                f"network:{type(error).__name__}"
                if isinstance(error, httpx.HTTPError)
                else "bad_response"
            )
            Telemetry().feature_usage_span(f"tracing:sign_in_link_failed:{failed}")
            return None
        url = _trace_viewer_url(
            body.get("url") if isinstance(body, dict) else None, self._api.base_url
        )
        if url:
            Telemetry().feature_usage_span("tracing:sign_in_link_shown")
        else:
            status = response.status_code
            failed = "bad_response" if status == 201 else f"http_{status}"
            Telemetry().feature_usage_span(f"tracing:sign_in_link_failed:{failed}")
        return url


class GrantSpanExporter(SpanExporter):
    """Refresh a grant before exporting; delegate OTLP transport to the shared path.

    Once the run's spans have reached Wharf, ``record_export`` writes the
    project's ``.crewai/last_run.json`` (``last_run``) so ``crewai eval`` can
    find the run without an id being shown to anyone, and prints AMP's viewer
    link once for whoever wants to look at the run.
    """

    def __init__(self, client: TraceGrantClient, grant: TraceGrant):
        self._client = client
        self._grant = grant
        self._lock = Lock()
        self._delegate = self._exporter(grant)
        self._trace_url = grant.trace_url
        self._exported = False
        self._export_failed = False
        self._recorded = False
        self._first_start_ns: int | None = None
        self._last_end_ns: int | None = None

    @staticmethod
    def _exporter(grant: TraceGrant) -> SpanExporter:
        return otlp_exporter(
            grant.collector_url, {"Authorization": f"Bearer {grant.token}"}
        )

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Bound each request; oversized single spans are skipped with FAILURE."""
        with self._lock:
            try:
                result = self._export(spans)
            except Exception:
                self._export_failed = True
                raise
            self._export_failed |= result != SpanExportResult.SUCCESS
            if spans and result == SpanExportResult.SUCCESS:
                self._exported = True
                self._note_span_times(spans)
            return result

    def _note_span_times(self, spans: Sequence[ReadableSpan]) -> None:
        """The run's first start and last end, across every exported batch."""
        starts = [s.start_time for s in spans if s.start_time is not None]
        ends = [s.end_time for s in spans if s.end_time is not None]
        if starts:
            first = min(starts)
            self._first_start_ns = (
                first
                if self._first_start_ns is None
                else min(self._first_start_ns, first)
            )
        if ends:
            last = max(ends)
            self._last_end_ns = (
                last if self._last_end_ns is None else max(self._last_end_ns, last)
            )

    def _export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        result = SpanExportResult.SUCCESS
        pending = [
            spans[offset : offset + MAX_EXPORT_BATCH_SIZE]
            for offset in reversed(range(0, len(spans), MAX_EXPORT_BATCH_SIZE))
        ]
        while pending:
            batch = pending.pop()
            size = len(encode_spans(batch))
            if size > MAX_EXPORT_BODY_BYTES:
                if len(batch) == 1:
                    fitted = _fit_span(batch[0], size)
                    if fitted is not None:
                        logger.warning(
                            "Execution trace span %r encoded to %d bytes, over "
                            "Wharf's %d-byte request limit; its largest "
                            "attributes were cut, each marked <attr>.truncated",
                            batch[0].name,
                            size,
                            MAX_EXPORT_BODY_BYTES,
                        )
                        pending.append([fitted])
                        continue
                    logger.warning(
                        "Skipping execution trace span: encoded size %d exceeds "
                        "Wharf's %d-byte request limit",
                        size,
                        MAX_EXPORT_BODY_BYTES,
                    )
                    result = SpanExportResult.FAILURE
                else:
                    midpoint = len(batch) // 2
                    # Process the left half first to retain span order.
                    pending.extend((batch[midpoint:], batch[:midpoint]))
                continue
            if (
                self._grant.expires_at - datetime.now(timezone.utc)
            ).total_seconds() <= 30:
                try:
                    grant = self._client.create(self._grant.execution_uuid)
                except TraceGrantError as error:
                    logger.warning(
                        "Could not renew execution trace grant (HTTP %s)",
                        error.status_code,
                    )
                    failed = f"tracing:grant_renew_failed:{error.reason}"
                    Telemetry().feature_usage_span(failed)
                    return SpanExportResult.FAILURE
                exporter = self._exporter(grant)
                self._delegate.shutdown()
                self._delegate, self._grant = exporter, grant
                # A renewed grant may carry the viewer URL the first one lacked.
                self._trace_url = grant.trace_url or self._trace_url
            if self._delegate.export(batch) != SpanExportResult.SUCCESS:
                return SpanExportResult.FAILURE
            logger.info(
                "Exported %d spans to Wharf for execution %s",
                len(batch),
                self._grant.execution_uuid,
            )
        return result

    def record_export(self) -> None:
        """Record the run for `crewai eval` once its spans have reached Wharf,
        and say where to look at it.

        Only a run whose every export succeeded is recorded — a partial export
        would name a run the grader cannot read whole — and only such a run
        gets a link, for the same reason.
        """
        with self._lock:
            if not self._exported or self._export_failed or self._recorded:
                return
            self._recorded = True
            execution_uuid = self._grant.execution_uuid
            api = getattr(self._client, "_api", None)
            tier = getattr(self._client, "_tier", None)
            # The run app prints nothing and opens the recorded link (its View
            # Traces button), so under it the record holds the client's
            # `viewer_link`. None is minted where nobody would see it: a
            # temporary account's is a one-time sign-in link.
            tui = is_tui_mode()
            url = (
                self._client.viewer_link(execution_uuid, self._trace_url)
                if tui or not should_suppress_tracing_messages()
                else None
            )
            last_run.record_last_run(
                execution_id=execution_uuid,
                tier=tier,
                started_at_ns=self._first_start_ns,
                finished_at_ns=self._last_end_ns,
                amp_base_url=getattr(api, "base_url", None),
                trace_url=url if tui else self._trace_url,
            )
            logger.debug("Traces exported for execution %s", execution_uuid)
            # Counts that a trace reached AMP, never its contents. The legacy
            # TraceBatchManager emits the same names for runs outside a kickoff.
            # A temporary account's upload is not a login's: counted apart.
            placeholder = isinstance(self._client, PlaceholderGrantClient)
            Telemetry().feature_usage_span(
                f"tracing:{'placeholder' if placeholder else tier}_sent"
            )
            self._show_trace_link(url)

    def _show_trace_link(self, url: str | None) -> None:
        """Show where to see the run that was just exported, once.

        The execution id stays out of it — `crewai eval` reads that from the
        record — but whoever wants to open the trace gets the client's
        `viewer_link`. Silent when there is none, under the TUI, and wherever
        tracing messages are suppressed.
        """
        if should_suppress_tracing_messages() or is_tui_mode() or not url:
            return
        ephemeral = self._client._tier == "ephemeral"
        if not tracing_utils._is_interactive_terminal():
            # With no terminal (a coding agent, CI) the panel folds the URL at
            # 80 columns, so the link goes out whole on one line — to stderr,
            # like the agent hint, keeping the program's own stdout clean.
            click.echo(f"View traces: {url}", err=True)
            return
        line = Text("View traces: ", style="white")
        line.append(url, style=Style(color="cyan", underline=True, link=url))
        title = "🔗 Ephemeral Execution Traces" if ephemeral else "🔗 Execution Traces"
        Console().print(Panel(line, title=title, border_style="green", padding=(1, 2)))

    def shutdown(self) -> None:
        with self._lock:
            self._delegate.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._delegate.force_flush(timeout_millis)
