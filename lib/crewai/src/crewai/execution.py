"""Per-run execution identity for OSS traces.

Wharf keys spans by ``crewai.execution_uuid``. Enterprise stamps that from the
Celery ``kickoff_id`` inside ``telemetry_session``. Standalone OSS has no such
session, so crew/flow ``kickoff`` creates a uuid for the **outermost** run and
nested kickoffs (crew-in-flow, AgentExecutor, child flows) inherit it via
contextvars on the execution thread.

Minting lives on the kickoff call path (not the event bus): bus handlers run
on worker threads and cannot publish contextvars back to the user thread.

Enterprise (or any host) can call :func:`set_execution_uuid` before kickoff;
:func:`begin_execution` will not overwrite it.
"""

from __future__ import annotations

from contextlib import ExitStack
import contextvars
from dataclasses import dataclass
import logging
import os
import sys
from types import TracebackType
from typing import TYPE_CHECKING
from uuid import uuid4


if TYPE_CHECKING:
    from crewai.telemetry.tracing.session import TraceSession


logger = logging.getLogger(__name__)


@dataclass
class ExecutionTrace:
    """Trace lifetime that can be rebound between deferred conversational turns."""

    session: TraceSession
    cleanup: ExitStack
    closed: bool = False

    def finish(
        self,
        error_type: type[BaseException] | None = None,
        error: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        if self.closed:
            return
        self.closed = True
        with self.session.activate():
            self.cleanup.__exit__(error_type, error, traceback)


_current_execution_uuid: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "crewai_execution_uuid", default=None
)
_execution_tracing: contextvars.ContextVar[
    tuple[ExecutionTrace, ExitStack, BaseException | None, TracebackType | None] | None
] = contextvars.ContextVar("crewai_execution_tracing", default=None)


def get_execution_uuid() -> str | None:
    """Return the active execution uuid, if any."""
    return _current_execution_uuid.get()


def set_execution_uuid(execution_uuid: str) -> contextvars.Token[str | None]:
    """Bind an execution uuid for the current context.

    Use this from enterprise / hosts that already own the run id (e.g. Celery
    ``kickoff_id``). Overwrites any previously bound value.
    """
    if not execution_uuid:
        raise ValueError("execution_uuid must be a non-empty string")
    return _current_execution_uuid.set(execution_uuid)


def clear_execution_uuid(token: contextvars.Token[str | None]) -> None:
    """Restore the execution uuid that was active before ``token`` was issued.

    ``token`` is required so this cannot wipe an outer kickoff's uuid.
    """
    _current_execution_uuid.reset(token)


def begin_execution(
    execution_uuid: str | None = None,
    *,
    tracing: bool | None = None,
    trace_session: ExecutionTrace | None = None,
) -> contextvars.Token[str | None] | None:
    """Start an execution context unless one is already active.

    The outermost crew or flow receives a new uuid by default. Nested
    executions inherit the active value and return no reset token.
    """
    if _current_execution_uuid.get() is not None:
        return None
    if trace_session is not None and _tracing_disabled(tracing):
        # Closing as a cancelled lifetime discards anonymous spans without a
        # consent prompt when tracing is disabled between deferred turns.
        trace_session.finish(GeneratorExit, GeneratorExit())
        trace_session = None
    if trace_session is not None and not trace_session.closed:
        execution_uuid = trace_session.session.context.kickoff_id
    else:
        trace_session = None
        execution_uuid = execution_uuid or str(uuid4())
    token = set_execution_uuid(execution_uuid)
    try:
        if trace_session is None:
            _start_tracing(execution_uuid, tracing)
        else:
            _activate_tracing(trace_session)
    except BaseException:
        clear_execution_uuid(token)
        raise
    return token


def _evaluation_trusts_this_amp() -> bool:
    """For a run `crewai eval` started: may the saved login go to the AMP this
    run would trace to? Any other run is not this rule's to decide (True)."""
    from crewai_core.eval_handshake import (
        evaluation_trusts_amp,
        run_awaited_by_evaluation,
    )
    from crewai_core.plus_api import PlusAPI

    if not run_awaited_by_evaluation():
        return True
    try:
        base_url = PlusAPI(api_key=None).base_url
    except Exception:
        return False
    return evaluation_trusts_amp(base_url)


def _tracing_disabled(tracing: bool | None) -> bool:
    """Tracing turned off for this run: `tracing=False`, or
    `CREWAI_TRACING_ENABLED` false when the run says nothing.

    `OTEL_SDK_DISABLED` is not one of them: it is the telemetry opt-out, a
    separate setting, and tracing has its own."""
    return tracing is False or (
        tracing is None
        and os.getenv("CREWAI_TRACING_ENABLED", "").lower() in ("false", "0")
    )


def _start_tracing(execution_uuid: str, tracing: bool | None) -> None:
    from crewai.events.listeners.tracing.utils import (
        _tell_coding_agent_how_to_trace,
        should_auto_collect_first_time_traces,
        should_enable_tracing,
    )
    from crewai.telemetry.tracing.context import get_trace_session

    if get_trace_session() is not None or _tracing_disabled(tracing):
        return
    enabled = should_enable_tracing(override=tracing)
    if not enabled and not should_auto_collect_first_time_traces():
        _tell_coding_agent_how_to_trace()
        return
    from crewai.telemetry.tracing.grants import (
        GrantSpanExporter,
        TraceGrantClient,
        resolve_tracing_credential,
    )
    from crewai.telemetry.tracing.session import TraceSession

    stack = ExitStack()
    # First-run discovery is local even if CLI credentials happen to exist.
    # The credential and its source are resolved ONCE: the pair that is sent is
    # the pair a refusal names, whatever the environment says afterwards.
    resolved = resolve_tracing_credential() if enabled else None
    if resolved is not None and not _evaluation_trusts_this_amp():
        # `crewai eval` started this run and decided, before the project's
        # `.env` was loaded, which AMP may receive the saved login. One that
        # `.env` chose instead gets an anonymous grant — never the login.
        logger.info(
            "Tracing this run anonymously: its AMP is not one crewai eval trusted"
        )
        resolved = None
    if resolved is None:
        from crewai.telemetry.tracing.ephemeral import ephemeral_tracing

        session = stack.enter_context(
            ephemeral_tracing(execution_uuid, first_time=not enabled)
        )
    else:
        from crewai.telemetry.telemetry import Telemetry
        from crewai.telemetry.tracing.grants import TraceGrantError

        credential_source, amp_credential = resolved
        try:
            # The constructor refuses a blank credential with the same error, so
            # it sits inside the same boundary as the grant request.
            client = TraceGrantClient(amp_credential)
            grant = client.create(execution_uuid)
        except TraceGrantError as error:
            # A trace is a record of the run, not a condition of it: a login
            # that expired or a token that was revoked must not take the run
            # down with it. The run goes on untraced and says so — never falls
            # back to an anonymous upload of a run whose owner is logged in.
            logger.warning(_untraced_because(error, credential_source))
            Telemetry().feature_usage_span(f"tracing:grant_failed:{error.reason}")
            stack.close()
            return
        exporter = GrantSpanExporter(client, grant)
        session = TraceSession(grant.execution_uuid, [exporter])

        def finish_authenticated_trace() -> None:
            if session.shutdown():
                exporter.record_export()

        stack.callback(finish_authenticated_trace)
    _activate_tracing(ExecutionTrace(session, stack))


# What each credential is called, and what fixes it when AMP refuses it: the one
# that was sent, never a different one — refreshing a login does nothing for a
# rejected CREWAI_USER_PAT.
_CREDENTIAL_FIX = {
    "pat": (
        "the CREWAI_USER_PAT token",
        "Replace it with a valid personal access token",
    ),
    "integration": (
        "the platform integration token",
        "Check the integration token this environment is given",
    ),
    "login": ("the saved login", "Run `crewai login` again"),
}


def _untraced_because(error: Exception, source: str | None) -> str:
    """The warning for a run AMP would not grant a trace to, naming the
    credential it refused and the fix for that one."""
    status = getattr(error, "status_code", None)
    if status in (401, 403):
        name, fix = _CREDENTIAL_FIX.get(source or "", ("the credential", "Check it"))
        return (
            f"This run is not traced: CrewAI AMP refused {name} (HTTP {status}). "
            f"{fix} to trace your runs."
        )
    return (
        f"This run is not traced: CrewAI AMP could not grant a trace "
        f"({f'HTTP {status}' if status else error}). The run itself is unaffected."
    )


def _activate_tracing(tracing: ExecutionTrace) -> None:
    activation = ExitStack()
    activation.enter_context(tracing.session.activate())
    # Kickoff may itself be called inside an except block (including the sync
    # Flow wrapper's event-loop detection). That is not a failure of this run.
    _, ambient_error, ambient_traceback = sys.exc_info()
    _execution_tracing.set((tracing, activation, ambient_error, ambient_traceback))


def end_execution(
    token: contextvars.Token[str | None] | None, *, defer: bool = False
) -> ExecutionTrace | None:
    """End an execution context owned by the current kickoff.

    Nested kickoffs pass ``None`` and leave the outer uuid in place.
    """
    if token is not None:
        tracing = _execution_tracing.get()
        try:
            if tracing is not None:
                lifetime, activation, ambient_error, ambient_traceback = tracing
                error_type, error, traceback = sys.exc_info()
                if error is ambient_error and traceback is ambient_traceback:
                    error_type, error, traceback = None, None, None
                try:
                    if defer and error is None and not lifetime.closed:
                        return lifetime
                    lifetime.finish(error_type, error, traceback)
                finally:
                    activation.close()
        finally:
            _execution_tracing.set(None)
            clear_execution_uuid(token)
    return None
