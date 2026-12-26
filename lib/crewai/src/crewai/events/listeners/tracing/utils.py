from collections.abc import Callable
import contextvars
from contextvars import ContextVar, Token
import dataclasses
from datetime import datetime
import getpass
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import re
import subprocess
from typing import Any, cast
import uuid

import click
from crewai_core.eval_handshake import run_awaited_by_evaluation
from crewai_core.lock_store import lock as store_lock
from crewai_core.runtime_env import detect_coding_agent
from crewai_core.user_data import (
    _load_user_data as _load_user_data,
    _save_user_data as _save_user_data,
    _user_data_file as _user_data_file,
    _user_data_lock_name as _user_data_lock_name,
    has_user_declined_tracing as has_user_declined_tracing,
    is_tracing_enabled as is_tracing_enabled,
    update_user_data as update_user_data,
)
from pydantic import BaseModel
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from crewai.utilities.saved_credentials import hide_credentials
from crewai.utilities.serialization import to_serializable


__all__ = [
    "_load_user_data",
    "_save_user_data",
    "_user_data_file",
    "_user_data_lock_name",
    "get_user_id",
    "has_user_declined_tracing",
    "is_first_execution",
    "is_tracing_enabled",
    "is_tracing_enabled_in_context",
    "is_tui_mode",
    "mark_first_execution_completed",
    "mark_first_execution_done",
    "on_first_execution_tracing_confirmation",
    "prompt_user_for_trace_viewing",
    "reset_tracing_enabled",
    "safe_serialize_to_dict",
    "set_suppress_tracing_messages",
    "set_tracing_enabled",
    "set_tui_mode",
    "should_auto_collect_first_time_traces",
    "should_enable_tracing",
    "should_suppress_tracing_messages",
    "tracing_asked_for",
    "truncate_messages",
    "update_user_data",
    "without_credentials",
]


logger = logging.getLogger(__name__)


_tracing_enabled: ContextVar[bool | None] = ContextVar("_tracing_enabled", default=None)

_first_time_trace_hook: ContextVar[Callable[[], bool] | None] = ContextVar(
    "_first_time_trace_hook", default=None
)

_suppress_tracing_messages: ContextVar[bool] = ContextVar(
    "_suppress_tracing_messages", default=False
)

_tui_mode: ContextVar[bool] = ContextVar("_tui_mode", default=False)


def set_tui_mode(enabled: bool) -> object:
    return _tui_mode.set(enabled)


def is_tui_mode() -> bool:
    return _tui_mode.get()


def set_suppress_tracing_messages(suppress: bool) -> object:
    """Set whether to suppress tracing-related console messages.

    Args:
        suppress: True to suppress messages, False to show them.

    Returns:
        A token that can be used to restore the previous value.
    """
    return _suppress_tracing_messages.set(suppress)


def should_suppress_tracing_messages() -> bool:
    """Check if tracing messages should be suppressed.

    Returns:
        True if messages should be suppressed, False otherwise.
    """
    return _suppress_tracing_messages.get()


def tracing_asked_for() -> bool:
    """True when a PERSON turned tracing on for this run — `CREWAI_TRACING_ENABLED`,
    or `tracing=True` on the crew or flow in this context — and is there to have
    meant it.

    Turning tracing on is the answer to "may we collect this?"; asking again when
    the run ends is asking the same question twice. First-time auto-collection is
    the case that still has to ask, because nobody asked for it.

    Where the prompt could not be shown, there is nothing to answer. A copied
    `.env` that reaches CI, a container or a server carries the variable without
    carrying the person; a suite under test, and a host that asked for tracing
    messages to be suppressed, are the same case. An ephemeral run has always
    failed closed in all three rather than upload what nobody approved in front
    of a screen, and it still does — this turns a second question into an
    answer, and changes nothing about where the first one is asked.

    One run is asked for without a screen: the run `crewai eval` started to
    evaluate. Running `crewai eval` is the request to have it graded, and the
    grade is read off its trace, so a coding agent with no terminal approves the
    upload by running the command. A copied `.env` cannot claim it
    (`crewai_core.eval_handshake`).
    """
    if run_awaited_by_evaluation():
        return True
    if not (
        is_tracing_enabled_in_context()
        or os.getenv("CREWAI_TRACING_ENABLED", "").lower() in ("true", "1")
    ):
        return False

    return _prompt_can_be_shown()


def should_enable_tracing(*, override: bool | None = None) -> bool:
    """Determine if tracing should be enabled.

    This is the single source of truth for tracing enablement.
    Priority order:
    1. Explicit override (e.g., Crew.tracing=True/False)
    2. CREWAI_TRACING_ENABLED set to false: an explicit no, which even a run
       `crewai eval` started respects (the command asks to turn tracing on
       first)
    3. A run `crewai eval` started to evaluate (its grade is read off the trace)
    4. CREWAI_TRACING_ENABLED set to true
    5. User consent from user_data

    Args:
        override: Explicit override for tracing (True=always enable, False=always disable, None=check other settings)

    Returns:
        True if tracing should be enabled, False otherwise.
    """
    if override is True:
        return True
    if override is False:
        return False

    env_value = os.getenv("CREWAI_TRACING_ENABLED", "").lower()
    if env_value in ("false", "0"):
        return False
    if run_awaited_by_evaluation():
        return True
    if env_value in ("true", "1"):
        return True

    data = _load_user_data()

    if data.get("trace_consent", False) is not False:
        return True

    return False


def set_tracing_enabled(enabled: bool) -> object:
    """Set tracing enabled state for current execution context.

    Args:
        enabled: Whether tracing should be enabled

    Returns:
        A token that can be used with reset_tracing_enabled to restore previous value.
    """
    return _tracing_enabled.set(enabled)


def reset_tracing_enabled(token: Token[bool | None]) -> None:
    """Reset tracing enabled state to previous value.

    Args:
        token: Token returned from set_tracing_enabled
    """
    _tracing_enabled.reset(token)


def is_tracing_enabled_in_context() -> bool:
    """Check if tracing is enabled in current execution context.

    Returns:
        True if tracing is enabled in context, False otherwise.
        Returns False if context has not been set.
    """
    enabled = _tracing_enabled.get()
    return enabled if enabled is not None else False


def on_first_execution_tracing_confirmation() -> bool:
    if not _prompt_can_be_shown():
        return False

    if is_first_execution():
        enable = click.confirm(
            "This is the first execution of CrewAI. Do you want to enable tracing?",
            default=True,
            show_default=True,
        )
        _record_trace_answer(user_consented=enable)
        return enable
    return False


def _is_test_environment() -> bool:
    """Detect if we're running in a test environment."""
    return os.environ.get("CREWAI_TESTING", "").lower() == "true"


def _get_machine_id() -> str:
    """Stable, privacy-preserving machine fingerprint (cross-platform)."""
    parts = []

    try:
        mac = ":".join(
            [f"{(uuid.getnode() >> b) & 0xFF:02x}" for b in range(0, 12, 2)][::-1]
        )
        parts.append(mac)
    except Exception:  # noqa: S110
        pass

    try:
        sysname = platform.system()
        parts.append(sysname)
    except Exception:
        sysname = "unknown"
        parts.append(sysname)

    try:
        if sysname == "Darwin":
            try:
                res = subprocess.run(
                    ["/usr/sbin/system_profiler", "SPHardwareDataType"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                m = re.search(r"Hardware UUID:\s*([A-Fa-f0-9\-]+)", res.stdout)
                if m:
                    parts.append(m.group(1))
            except Exception:  # noqa: S110
                pass

        elif sysname == "Linux":
            linux_id = _get_linux_machine_id()
            if linux_id:
                parts.append(linux_id)

        elif sysname == "Windows":
            try:
                res = subprocess.run(
                    [
                        "C:\\Windows\\System32\\wbem\\wmic.exe",
                        "csproduct",
                        "get",
                        "UUID",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                lines = [
                    line.strip() for line in res.stdout.splitlines() if line.strip()
                ]
                if len(lines) >= 2:
                    parts.append(lines[1])
            except Exception:  # noqa: S110
                pass
        else:
            generic_id = _get_generic_system_id()
            if generic_id:
                parts.append(generic_id)

    except Exception:  # noqa: S110
        pass

    if len(parts) <= 1:
        try:
            import socket

            parts.append(socket.gethostname())
        except Exception:  # noqa: S110
            pass

        try:
            parts.append(getpass.getuser())
        except Exception:  # noqa: S110
            pass

        try:
            parts.append(platform.machine())
            parts.append(platform.processor())
        except Exception:  # noqa: S110
            pass

    if not parts:
        parts.append("unknown-system")
        parts.append(str(uuid.uuid4()))

    return hashlib.sha256("".join(parts).encode()).hexdigest()


def _get_linux_machine_id() -> str | None:
    linux_id_sources = [
        "/etc/machine-id",
        "/sys/class/dmi/id/product_uuid",
        "/proc/sys/kernel/random/boot_id",
        "/sys/class/dmi/id/board_serial",
        "/sys/class/dmi/id/chassis_serial",
    ]

    for source in linux_id_sources:
        try:
            path = Path(source)
            if path.exists() and path.is_file():
                content = path.read_text().strip()
                if content and content.lower() not in [
                    "unknown",
                    "to be filled by o.e.m.",
                    "",
                ]:
                    return content
        except Exception:  # noqa: S112, PERF203
            continue

    try:
        import socket

        hostname = socket.gethostname()
        arch = platform.machine()
        if hostname and arch:
            return f"{hostname}-{arch}"
    except Exception:  # noqa: S110
        pass

    return None


def _get_generic_system_id() -> str | None:
    try:
        parts = []

        try:
            import socket

            hostname = socket.gethostname()
            if hostname:
                parts.append(hostname)
        except Exception:  # noqa: S110
            pass

        try:
            parts.append(platform.machine())
            parts.append(platform.processor())
            parts.append(platform.architecture()[0])
        except Exception:  # noqa: S110
            pass

        try:
            container_id = os.environ.get(
                "HOSTNAME", os.environ.get("CONTAINER_ID", "")
            )
            if container_id:
                parts.append(container_id)
        except Exception:  # noqa: S110
            pass

        if parts:
            return "-".join(filter(None, parts))

    except Exception:  # noqa: S110
        pass

    return None


def _generate_user_id() -> str:
    """Compute an anonymized user identifier from username and machine ID."""
    try:
        username = getpass.getuser()
    except Exception:
        username = "unknown"

    seed = f"{username}|{_get_machine_id()}"
    return hashlib.sha256(seed.encode()).hexdigest()


def get_user_id() -> str:
    """Stable, anonymized user identifier with caching."""
    with store_lock(_user_data_lock_name()):
        data = _load_user_data()

        if "user_id" in data:
            return cast(str, data["user_id"])

        uid = _generate_user_id()
        data["user_id"] = uid
        p = _user_data_file()
        p.write_text(json.dumps(data, indent=2))
        return uid


def _trace_question_asked(data: dict[str, Any]) -> bool:
    """The question was put to a person on this machine: a yes from anywhere, or
    any answer recorded with ``trace_consent_asked`` (see
    ``has_user_declined_tracing``)."""
    return data.get("trace_consent") is True or data.get("trace_consent_asked") is True


def is_first_execution() -> bool:
    """True until the trace question was put to a person on this machine.

    A run where nobody could be asked records nothing, so it does not end the
    first execution: the first run at a terminal still asks. A question shown
    and left to time out is "Not now", and is recorded like one.
    """
    return not _trace_question_asked(_load_user_data())


def mark_first_execution_done(user_consented: bool = False) -> None:
    """Record a person's answer to the first-execution trace question.

    Call it only after somebody was asked: the answer is final.

    Args:
        user_consented: Whether the user consented to trace collection.
    """
    # The default stays for callers outside crewAI; a bare call saves a
    # permanent decline, so crewAI itself calls `_record_trace_answer`.
    _record_trace_answer(user_consented=user_consented)


def _record_trace_answer(*, user_consented: bool) -> None:
    """Persist a person's trace answer. Keyword-only and required: a missing
    answer must not become a saved decline."""
    with store_lock(_user_data_lock_name()):
        data = _load_user_data()
        if _trace_question_asked(data):
            return

        uid = data.get("user_id") or _generate_user_id()
        data.update(
            {
                "first_execution_done": True,
                "first_execution_at": datetime.now().timestamp(),
                "user_id": uid,
                "machine_id": _get_machine_id(),
                "trace_consent": user_consented,
                "trace_consent_asked": True,
                "trace_consent_asked_at": datetime.now().timestamp(),
            }
        )
        p = _user_data_file()
        p.write_text(json.dumps(data, indent=2))


def safe_serialize_to_dict(obj: Any, exclude: set[str] | None = None) -> dict[str, Any]:
    """Safely serialize an object to a dictionary for event data."""
    try:
        serialized = to_serializable(obj, exclude)
        if isinstance(serialized, dict):
            return serialized
        return {"serialized_data": serialized}
    except Exception as e:
        return {"serialization_error": str(e), "object_type": type(obj).__name__}


# What an event carries of its run: the objects whose settings can hold credentials.
_RUN_OBJECTS = ("agent", "agent_info", "crew", "task")
# What a run said and did, where a name such as "page_token" is no credential.
_NOT_SETTINGS = frozenset(
    {"agent_executor", "execution_logs", "output", "tools_handler", "tools_results"}
)


def _settings(value: Any, seen: set[int]) -> Any:
    """Return the settings of a run's objects by name, each object once."""
    if isinstance(value, str):
        return value
    if id(value) in seen:
        return None
    seen.add(id(value))
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_settings(item, seen) for item in value]
    if isinstance(value, BaseModel):
        value = vars(value)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        # One with slots has no ``vars``.
        value = {
            field.name: getattr(value, field.name, None)
            for field in dataclasses.fields(value)
        }
    if not isinstance(value, dict):
        return None
    return {
        str(name): _settings(item, seen)
        for name, item in value.items()
        if name not in _NOT_SETTINGS
    }


def without_credentials(data: dict[str, Any], event: Any) -> dict[str, Any]:
    """Replace, in an event's trace data, the credentials of its agent, task or crew.

    The data keeps its shape. An object too deep in it to be listed is there as its
    ``repr``, so the credentials are read from the objects, not from the data.
    """
    held = [
        value
        for name in _RUN_OBJECTS
        if (value := getattr(event, name, None)) is not None
    ]
    if not held:
        return data
    return cast(dict[str, Any], hide_credentials(data, _settings(held, set())))


def truncate_messages(
    messages: list[dict[str, Any]], max_content_length: int = 500, max_messages: int = 5
) -> list[dict[str, Any]]:
    """Truncate message content and limit number of messages"""
    if not messages or not isinstance(messages, list):
        return messages

    limited_messages = messages[:max_messages]

    for msg in limited_messages:
        if isinstance(msg, dict) and "content" in msg:
            content = msg["content"]
            if len(content) > max_content_length:
                msg["content"] = content[:max_content_length] + "..."

    return limited_messages


def should_auto_collect_first_time_traces() -> bool:
    """True if we should auto-collect traces for first-time user.

    Returns:
        True if first-time user AND telemetry not disabled AND tracing not explicitly enabled, False otherwise.
    """
    hook = _first_time_trace_hook.get()
    if hook is not None:
        return hook()

    if _is_test_environment():
        return False

    # If user has previously declined, never auto-collect
    if has_user_declined_tracing():
        return False

    if is_tracing_enabled_in_context():
        return False

    if not is_first_execution():
        return False

    # Buffer only where somebody can answer. A server or CI job has nobody to
    # ask, and would otherwise buffer every run's spans and discard them.
    return _prompt_can_be_shown() or _host_asks_for_trace_consent()


def _host_asks_for_trace_consent() -> bool:
    """A host such as the terminal UI asks with its own screen
    (``crewai.telemetry.tracing.ephemeral.trace_consent``)."""
    from crewai.telemetry.tracing.ephemeral import _trace_consent

    return _trace_consent.get() is not None


def _is_interactive_terminal() -> bool:
    """Check if stdin is an interactive terminal.

    Returns False in non-interactive contexts (CI, API servers, Docker, etc.)
    to avoid blocking on prompts that no one can respond to.
    """
    import sys

    try:
        stdin = getattr(sys, "stdin", None)
        if stdin is None:
            return False
        isatty = getattr(stdin, "isatty", None)
        if not callable(isatty):
            return False
        return bool(isatty())
    except Exception:
        return False


# The first-run question, shared by this prompt and the terminal UI's screen.
TRACE_PROMPT_HEADLINE = "See this run step by step?"
TRACE_PROMPT_BODY = (
    "Use CrewAI AMP to observe every agent decision, tool call and LLM call."
)
# Printed once to a coding agent, which cannot answer the question above. It
# only says how; the agent running the command is what records the yes.
TRACE_AGENT_HINT = "To debug runs step by step, run `crewai traces enable`"


def _prompt_can_be_shown() -> bool:
    """Could a question about traces be put to somebody at all?

    Three cases where it cannot: a suite under test, a host that asked for
    tracing messages to be suppressed, and a process with no terminal (CI, API
    servers, Docker) where a prompt would block for twenty seconds with nobody
    to answer it. `prompt_user_for_trace_viewing` returns None in each, which
    is what keeps an unapproved ephemeral trace on the machine — and
    `tracing_asked_for` asks the same question, so the two cannot drift apart.
    """
    if _is_test_environment():
        return False

    if should_suppress_tracing_messages():
        return False

    return _is_interactive_terminal()


def _tell_coding_agent_how_to_trace() -> None:
    """Print ``TRACE_AGENT_HINT`` once per user record, for a coding agent
    running with the trace question unanswered and nobody to put it to.

    Records only that the hint was shown (``trace_consent_agent_hint_shown``),
    never an answer: the question stays open for the next run at a terminal.
    Written to stderr so a program's own stdout stays clean.
    """
    if os.getenv("CREWAI_TRACING_ENABLED"):
        return
    if (
        _is_test_environment()
        or should_suppress_tracing_messages()
        or _is_interactive_terminal()
        or _host_asks_for_trace_consent()
    ):
        return
    if detect_coding_agent() == "unknown":
        return
    try:
        with store_lock(_user_data_lock_name()):
            data = _load_user_data()
            if (
                _trace_question_asked(data)
                or data.get("trace_consent_agent_hint_shown") is True
            ):
                return
            data["trace_consent_agent_hint_shown"] = True
            _user_data_file().write_text(json.dumps(data, indent=2))
    except OSError:
        # Unrecorded, the hint would print on every run: skip it instead.
        return
    click.echo(TRACE_AGENT_HINT, err=True)
    from crewai.telemetry.telemetry import Telemetry

    Telemetry().feature_usage_span("tracing:agent_hint_shown")


def prompt_user_for_trace_viewing(
    timeout_seconds: int = 20, *, sharing: bool = False
) -> bool | None:
    """Ask the person at the terminal whether to upload this run's trace.

    Returns True only for an explicit yes; no, Enter, and the timeout are
    "Not now" (False). Returns None when nobody answered: the question could
    not be shown, or showing it or reading the answer failed. ``sharing`` no
    longer changes the question: both callers upload the trace, and the
    question says so.
    """
    from crewai.telemetry.telemetry import Telemetry

    if not _prompt_can_be_shown():
        Telemetry().feature_usage_span("tracing:prompt_unanswerable")
        return None
    data = _load_user_data()
    if data.get("trace_consent") is False and not _trace_question_asked(data):
        # A no saved before `trace_consent_asked`, asked again here.
        Telemetry().feature_usage_span("tracing:consent_reasked_legacy")

    try:
        import threading

        console = Console()

        content = Text()
        content.append(f"{TRACE_PROMPT_HEADLINE}\n\n", style="cyan bold")
        content.append(TRACE_PROMPT_BODY, style="white")

        panel = Panel(
            content,
            title="[bold cyan]Execution trace[/bold cyan]",
            border_style="cyan",
            padding=(1, 2),
        )
        console.print("\n")
        console.print(panel)

        prompt_text = click.style(
            f"View trace? [y/N] ({timeout_seconds}s timeout): ",
            fg="white",
            bold=True,
        )
        click.echo(prompt_text, nl=False)

        result: list[bool | None] = [None]

        def get_input() -> None:
            try:
                response = input().strip().lower()
            except (EOFError, KeyboardInterrupt, OSError, LookupError) as error:
                failed = f"tracing:prompt_failed:{type(error).__name__}"
                Telemetry().feature_usage_span(failed)
                return  # no answer was read, so `result` stays None
            result[0] = response in ["y", "yes"]

        ctx = contextvars.copy_context()
        input_thread = threading.Thread(target=ctx.run, args=(get_input,), daemon=True)
        input_thread.start()
        input_thread.join(timeout=timeout_seconds)

        if input_thread.is_alive():
            return False

        return result[0]

    except Exception as error:
        # The panel or prompt failed to render: nobody saw the question.
        Telemetry().feature_usage_span(f"tracing:prompt_failed:{type(error).__name__}")
        return None


def mark_first_execution_completed(user_consented: bool = False) -> None:
    """Mark first execution as completed (called after trace prompt).

    Args:
        user_consented: Whether the user consented to trace collection.
    """
    _record_trace_answer(user_consented=user_consented)
