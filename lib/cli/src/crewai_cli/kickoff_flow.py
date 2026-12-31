from __future__ import annotations

from collections.abc import Callable, Sequence
from contextvars import ContextVar
import importlib
import inspect
from pathlib import Path
import subprocess
import sys
from typing import Any, NoReturn

import click

from crewai_cli.input_prompt import is_interactive
from crewai_cli.run_crew import record_run_stopped, stops_run_as


def _project_script_target(script_name: str) -> str | None:
    try:
        from crewai_cli.utils import read_toml

        pyproject = read_toml()
    except Exception:
        return None

    target = pyproject.get("project", {}).get("scripts", {}).get(script_name)
    return target if isinstance(target, str) else None


def _prepare_project_import_path() -> None:
    cwd = Path.cwd()
    for path in (cwd / "src", cwd):
        path_str = str(path)
        if path.exists() and path_str not in sys.path:
            sys.path.insert(0, path_str)


def _find_conversational_flow_in_kickoff_script() -> Any | None:
    """Return the conversational Flow class the ``kickoff`` script's module
    defines, else a conversational Flow instance it holds, else None."""
    target = _project_script_target("kickoff")
    if not target or ":" not in target:
        return None

    module_name, _callable_name = target.split(":", 1)
    _prepare_project_import_path()

    try:
        module = importlib.import_module(module_name)
        from crewai.flow.flow import Flow
    except Exception:
        return None

    for value in vars(module).values():
        if (
            inspect.isclass(value)
            and value is not Flow
            and issubclass(value, Flow)
            and getattr(value, "conversational", False)
        ):
            return value

    for value in vars(module).values():
        if (
            isinstance(value, Flow)
            and getattr(value, "conversational", False)
            and callable(getattr(value, "handle_turn", None))
        ):
            return value

    return None


def _find_flow_class_in_kickoff_script() -> Any | None:
    """Return the one Flow subclass the ``kickoff`` script's module defines,
    else None. A flow checkpoint holds state but not the flow's class, so
    resuming one needs the class from the project, as conversational flows
    already do."""
    target = _project_script_target("kickoff")
    if not target or ":" not in target:
        return None

    module_name, _callable_name = target.split(":", 1)
    _prepare_project_import_path()

    try:
        module = importlib.import_module(module_name)
        from crewai.flow.flow import Flow
    except Exception:
        return None

    # Defined in the module, not merely imported into it; a set because one
    # class bound under two names is one flow. Anything but exactly one is
    # ambiguous, and guessing could restore onto the wrong class.
    flows = {
        value
        for value in vars(module).values()
        if inspect.isclass(value)
        and issubclass(value, Flow)
        and value.__module__ == module.__name__
    }
    return flows.pop() if len(flows) == 1 else None


def _load_conversational_flow_from_kickoff_script() -> Any | None:
    found = _find_conversational_flow_in_kickoff_script()
    if inspect.isclass(found):
        with stops_run_as("load_failed"):
            return found()
    return found


def _kickoff_flow_with_inputs(inputs: dict[str, Any]) -> Any:
    """Kick off the project's flow with ``inputs``, as AMP does: the flow class
    defined in the ``kickoff`` script's module, ``FlowClass().kickoff(inputs=...)``.

    ``main.py``'s own ``kickoff()`` is not called, so a project scaffolded before
    it read inputs still gets them instead of silently running on defaults.
    """
    target = _project_script_target("kickoff")
    if not target or ":" not in target:
        record_run_stopped("invalid_project")
        raise click.UsageError(
            "--inputs needs a `kickoff` script in [project.scripts] that points "
            "at the module defining the flow"
        )
    module_name = target.split(":", 1)[0]
    _prepare_project_import_path()
    with stops_run_as("load_failed"):
        module = importlib.import_module(module_name)
        from crewai.flow.flow import Flow

    # A set: one class bound under two names (`MyFlow = ContentFlow`) is one flow.
    flows = list(
        {
            value
            for value in vars(module).values()
            if inspect.isclass(value)
            and issubclass(value, Flow)
            and value.__module__ == module.__name__
        }
    )
    if len(flows) != 1:
        found = ", ".join(sorted(flow.__name__ for flow in flows)) or "none"
        record_run_stopped("load_failed")
        raise click.UsageError(
            f"--inputs needs exactly one Flow class defined in {module_name}; "
            f"found: {found}"
        )
    if getattr(flows[0], "conversational", False):
        record_run_stopped("unsupported_option")
        raise click.UsageError(
            "--inputs is not supported for a conversational flow; it takes "
            "messages, not inputs"
        )
    with stops_run_as("load_failed"):
        flow = flows[0]()
    return flow.kickoff(inputs=inputs)


def _exit_without_chat_terminal() -> NoReturn:
    """Explain how to drive a conversational flow headless, then exit 1.

    The chat TUI would block on a terminal that is not there. Callers check
    ``is_interactive()`` themselves, before any fallback of their own.
    """
    record_run_stopped("no_terminal")
    click.secho(
        "  This flow is conversational, which needs an interactive terminal.\n"
        "  Drive it from Python instead: `flow.handle_turn(message, "
        "session_id=...)` per message, or `flow.stream_turn(...)` to stream.",
        fg="yellow",
        err=True,
    )
    raise SystemExit(1)


# Called once the chat TUI has closed while a turn is still waiting on its
# provider, before the process would wait for that turn. Only a process that
# runs nothing but this chat (`crewai run`) sets one, to end itself at once.
on_abandoned_turn: ContextVar[Callable[[], None] | None] = ContextVar(
    "crewai_on_abandoned_turn", default=None
)


def _run_conversational_flow_tui(
    flow: Any,
    definition: str | Path | None = None,
    *,
    stream: bool | None = None,
    session_id: str | None = None,
    exit_commands: Sequence[str] = ("exit", "quit"),
    defer_trace_finalization: bool = True,
    **handle_turn_kwargs: Any,
) -> Any:
    from crewai.events.event_listener import EventListener

    from crewai_cli.crew_run_tui import CrewRunApp

    EventListener()  # ensures we get events from the TUI

    app = CrewRunApp(
        crew_name=getattr(flow, "name", None) or type(flow).__name__,
        conversational=True,
    )
    app._flow = flow
    app._conversation_stream = stream
    app._conversation_turn_kwargs = dict(handle_turn_kwargs)
    if session_id is not None:
        app._conversation_turn_kwargs["session_id"] = session_id
    app._conversation_exit_commands = {command.lower() for command in exit_commands}
    app._conversation_defer_trace_finalization = defer_trace_finalization
    app._on_abandoned_turn = on_abandoned_turn.get()
    app.run()

    if getattr(app, "_want_traced_rerun", False):
        # This conversational flow again (by its definition, when it was named
        # by one), traced, then evaluated.
        from crewai_cli.run_crew import _chain_traced_rerun

        _chain_traced_rerun({"definition": str(definition) if definition else None})

    if app._status == "failed":
        raise click.ClickException(
            getattr(app, "_error", None) or "Conversation failed"
        )

    return app._crew_result


def kickoff_flow() -> None:
    """
    Kickoff the flow by running a command in the UV environment.
    """
    flow = _load_conversational_flow_from_kickoff_script()
    if flow is not None:
        if not is_interactive():
            _exit_without_chat_terminal()
        _run_conversational_flow_tui(flow)
        return

    command = ["uv", "run", "kickoff"]

    try:
        result = subprocess.run(command, capture_output=False, text=True, check=True)  # noqa: S603

        if result.stderr:
            click.echo(result.stderr, err=True)

    except subprocess.CalledProcessError as e:
        click.echo(f"An error occurred while running the flow: {e}", err=True)
        click.echo(e.output, err=True)

    except Exception as e:
        click.echo(f"An unexpected error occurred: {e}", err=True)
