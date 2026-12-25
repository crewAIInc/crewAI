import contextvars
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.crew_events import CrewKickoffStartedEvent
from crewai.events.types.flow_events import (
    FlowStartedEvent,
    MethodExecutionFailedEvent,
    MethodExecutionFinishedEvent,
    MethodExecutionPausedEvent,
    MethodExecutionStartedEvent,
)
from crewai.events.types.memory_events import (
    MemorySaveCompletedEvent,
    MemorySaveFailedEvent,
    MemorySaveStartedEvent,
)
from crewai.events.types.observation_events import (
    GoalAchievedEarlyEvent,
    PlanRefinementEvent,
    PlanReplanTriggeredEvent,
    PlanStepCompletedEvent,
    PlanStepStartedEvent,
    StepObservationCompletedEvent,
    StepObservationFailedEvent,
    StepObservationStartedEvent,
)
from crewai.events.types.tool_usage_events import (
    ToolUsageErrorEvent,
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
)
from crewai_cli import crew_run_tui, run_crew
from crewai_cli.authentication.token import AuthError
from crewai_cli.command import AuthenticationRequiredError, PlusAPIMixin
from crewai_cli.crew_run_tui import (
    _LOG_ARGS_TEXT_LIMIT,
    _LOG_RESULT_TEXT_LIMIT,
    _LOG_TRUNCATION_SUFFIX,
    CrewRunApp,
    _format_json_in_text,
    _try_parse_structured,
)
import httpx
import pytest
from rich.text import Text
from textual.app import App
from textual.pilot import Pilot
from textual.widgets import Button, Static


@pytest.fixture(autouse=True)
def _awaiting_files_stay_in_tmp(tmp_path, monkeypatch):
    """The waiting-evaluation token file belongs to the user's crewAI data
    directory; a test keeps it in its own."""
    monkeypatch.setattr(
        "crewai_cli.crew_run_tui._awaiting_dir", lambda: tmp_path / "eval-awaiting"
    )



def _app_with_plan() -> CrewRunApp:
    app = CrewRunApp()
    app._plan = {
        "plan": "Demo plan",
        "steps": [
            {"step_number": 1, "description": "First"},
            {"step_number": 2, "description": "Second"},
            {"step_number": 3, "description": "Third"},
        ],
    }
    app._plan_step_status = {1: "pending", 2: "pending", 3: "pending"}
    return app


def _log_entry(name: str) -> dict:
    now = time.time()
    return {
        "tool_name": name,
        "status": "success",
        "args": None,
        "result": f"{name} result",
        "error": None,
        "start_time": now,
        "duration": 1.0,
        "task_idx": 1,
    }


def _emit_event(event: object) -> None:
    future = crewai_event_bus.emit(None, event)
    if future:
        future.result(timeout=5)


def test_chain_deploy_skips_validation_after_auth_retry(monkeypatch) -> None:
    create_calls: list[dict[str, object]] = []
    login_calls: list[bool] = []

    class FakeDeployCommand:
        attempts = 0

        def create_crew(self, **kwargs) -> None:
            create_calls.append(kwargs)
            FakeDeployCommand.attempts += 1
            if FakeDeployCommand.attempts == 1:
                raise AuthenticationRequiredError

    class FakeAuthenticationCommand:
        def login(self, source: str) -> None:
            assert source == "deploy"
            login_calls.append(True)

    monkeypatch.setattr("crewai_cli.deploy.main.DeployCommand", FakeDeployCommand)
    monkeypatch.setattr(
        "crewai_cli.authentication.main.AuthenticationCommand",
        FakeAuthenticationCommand,
    )

    run_crew._chain_deploy()

    assert create_calls == [
        {"confirm": True, "skip_validate": True, "source": "tui"},
        {"confirm": True, "skip_validate": True, "source": "tui"},
    ]
    assert login_calls == [True]


def test_chain_deploy_does_not_login_for_deploy_exit(monkeypatch, capsys) -> None:
    create_calls: list[dict[str, object]] = []
    login_calls: list[bool] = []

    class FakeDeployCommand:
        def create_crew(self, **kwargs) -> None:
            create_calls.append(kwargs)
            raise SystemExit(42)

    class FakeAuthenticationCommand:
        def login(self, source: str) -> None:
            assert source == "deploy"
            login_calls.append(True)

    monkeypatch.setattr("crewai_cli.deploy.main.DeployCommand", FakeDeployCommand)
    monkeypatch.setattr(
        "crewai_cli.authentication.main.AuthenticationCommand",
        FakeAuthenticationCommand,
    )

    run_crew._chain_deploy()

    assert create_calls == [{"confirm": True, "skip_validate": True, "source": "tui"}]
    assert login_calls == []
    assert "Deploy failed with exit code 42" in capsys.readouterr().out


def test_view_traces_opens_the_link_crewai_recorded_for_this_run(monkeypatch) -> None:
    """crewAI prints that link after a run but never under a TUI, so the button
    reads it off the record crewAI wrote — matched to THIS app's execution."""
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    monkeypatch.setattr(
        crew_run_tui,
        "_recorded_run",
        lambda uuid: {"execution_id": uuid, "trace_url": "https://amp.example/t/1"}
        if uuid == "run-this-app"
        else None,
    )
    opened: list[str] = []
    monkeypatch.setattr(CrewRunApp, "_open_report", lambda self, url: opened.append(url))
    monkeypatch.setattr(app, "notify", Mock())

    app.on_button_pressed(SimpleNamespace(button=SimpleNamespace(id="btn-traces")))

    app._telemetry.feature_usage_span.assert_called_once_with("cli_usage:view_traces")
    assert opened == ["https://amp.example/t/1"]


@pytest.mark.parametrize(
    ("record", "said"),
    [
        (None, "not traced"),
        ({"execution_id": "run-this-app"}, "granted no link"),
    ],
)
def test_view_traces_says_which_of_the_two_reasons_there_is_no_link(
    monkeypatch, record, said
) -> None:
    """A run nobody traced and a traced run AMP gave no link for are different
    problems, and only one of them is the reader's to fix."""
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    monkeypatch.setattr(crew_run_tui, "_recorded_run", lambda uuid: record)
    monkeypatch.setattr(
        CrewRunApp, "_open_report", lambda self, url: pytest.fail("nothing to open")
    )
    notices: list[str] = []
    monkeypatch.setattr(app, "notify", lambda message, **kwargs: notices.append(message))

    app.on_button_pressed(SimpleNamespace(button=SimpleNamespace(id="btn-traces")))

    assert said in notices[0]


_AMP = "https://amp.test"
_SIGN_IN_URL = f"{_AMP}/trace_sign_in?code=one-time"
_EXPIRES = datetime(2030, 1, 8, tzinfo=timezone.utc)
_EXECUTION_ID = "11111111-1111-1111-1111-111111111111"


@pytest.fixture
def amp_store(tmp_path, monkeypatch):
    """CrewAI AMP at _AMP, with this machine's credentials in tmp_path."""
    from crewai_core.token_manager import TokenManager

    store = tmp_path / "account" / "crewai" / "credentials"
    store.mkdir(parents=True)
    monkeypatch.setattr(
        TokenManager, "_get_secure_storage_path", staticmethod(lambda: store)
    )
    monkeypatch.setattr(
        "crewai_core.token_manager.account_data_dir", lambda: tmp_path / "account"
    )
    monkeypatch.setenv("CREWAI_PLUS_URL", _AMP)


def _save_placeholder(token: str):
    from crewai_core.auth.placeholder import Placeholder
    from crewai_core.token_manager import TokenManager

    placeholder = Placeholder(
        token=token,
        organization_uuid="org-uuid",
        expires_at=_EXPIRES,
        claim_url=f"{_AMP}/claim?code=for-{token}",
        origin=_AMP,
    )
    TokenManager(file_path="placeholder.enc").save_tokens(
        json.dumps(
            {
                "token": token,
                "organization_uuid": placeholder.organization_uuid,
                "expires_at": _EXPIRES.isoformat(),
                "claim_url": placeholder.claim_url,
                "origin": _AMP,
            }
        ),
        int(_EXPIRES.timestamp()),
    )
    return placeholder


async def _run_that_uploads(app: CrewRunApp, upload) -> list[str]:
    """A run whose trace upload the app is asked about, then UPLOAD (what
    crewAI's upload leaves behind), then the run's end; what the app said."""
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(message)  # type: ignore[method-assign]
    app._tracing_was_asked_for = lambda: True  # type: ignore[method-assign]
    async with app.run_test(size=(100, 40)) as pilot:
        assert app._request_trace_consent() is True
        upload()
        app._on_crew_done("final output")
        await pilot.pause()
    return notices


@pytest.mark.asyncio
@pytest.mark.usefixtures("amp_store")
async def test_an_account_the_upload_created_is_announced_in_the_app() -> None:
    """crewAI's own announcement is silenced under the app, so the app shows it,
    in the same words, with the claim link."""
    notices = await _run_that_uploads(
        CrewRunApp(), lambda: _save_placeholder("pat_new")
    )

    assert notices == [
        "Created a temporary CrewAI account for this project; it expires on "
        "2030-01-08.\nKeep it by signing up at "
        "https://amp.test/claim?code=for-pat_new, or run `crewai login` to use "
        "your own account instead."
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("amp_store")
async def test_an_account_saved_before_the_upload_is_not_announced() -> None:
    _save_placeholder("pat_saved")

    notices = await _run_that_uploads(CrewRunApp(), lambda: None)

    assert notices == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("amp_store")
async def test_a_run_whose_upload_was_never_asked_about_announces_nothing() -> None:
    """A logged-in run's trace is not buffered, so nobody asks about it."""
    app = CrewRunApp()
    notices: list[str] = []
    app.notify = lambda message, **kwargs: notices.append(message)  # type: ignore[method-assign]
    async with app.run_test(size=(100, 40)) as pilot:
        _save_placeholder("pat_other")
        app._on_crew_done("final output")
        await pilot.pause()

    assert notices == []


@pytest.mark.parametrize(
    ("account", "opened_url"),
    [
        ("temporary", _SIGN_IN_URL),
        ("login", f"{_AMP}/crewai_plus/otel_traces/{_EXECUTION_ID}"),
    ],
)
@pytest.mark.usefixtures("amp_store")
def test_view_traces_opens_the_sign_in_link_for_a_temporary_account(
    monkeypatch, tmp_path, account, opened_url
) -> None:
    """crewAI uploads the run as the app runs it (messages silenced) and records
    it; the button then opens a temporary account's one-time sign-in link, and
    a login's own trace page."""
    from crewai.events.listeners.tracing.utils import (
        set_suppress_tracing_messages,
        set_tui_mode,
    )
    from crewai.telemetry.tracing import last_run
    from crewai.telemetry.tracing.grants import (
        GrantSpanExporter,
        PlaceholderGrantClient,
        TraceGrantClient,
    )
    from crewai_core.plus_api import PlusAPI
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    def amp(self, method, endpoint, *, json=None, timeout=None, **kwargs):
        if endpoint.endswith("/sign_in_links"):
            return httpx.Response(201, json={"url": _SIGN_IN_URL})
        return httpx.Response(
            200,
            json={
                "token": "grant-token",
                "collector_url": "https://collector.test/v1/traces",
                "execution_uuid": _EXECUTION_ID,
                "tier": "authenticated",
                "expires_at": "2099-01-01T00:00:00+00:00",
                "trace_url": f"{_AMP}/crewai_plus/otel_traces/{_EXECUTION_ID}",
            },
        )

    monkeypatch.setattr(PlusAPI, "_make_request", amp)
    monkeypatch.setattr(
        GrantSpanExporter,
        "_exporter",
        staticmethod(lambda grant: InMemorySpanExporter()),
    )
    monkeypatch.setattr(last_run, "project_dir", lambda: tmp_path)
    monkeypatch.setattr(last_run, "recording_enabled", lambda: True)
    client = (
        PlaceholderGrantClient(_save_placeholder("pat_new"), _AMP)
        if account == "temporary"
        else TraceGrantClient("login-token", base_url=_AMP)
    )
    exporter = GrantSpanExporter(client, client.create(_EXECUTION_ID))
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    span = TracerProvider().get_tracer("test").start_span("execute flow")
    span.end()
    set_tui_mode(True)
    set_suppress_tracing_messages(True)
    try:
        exporter.export([span])
        exporter.record_export()
    finally:
        set_suppress_tracing_messages(False)
        set_tui_mode(False)

    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    app._execution_uuid = _EXECUTION_ID
    opened: list[str] = []
    monkeypatch.setattr(CrewRunApp, "_open_report", lambda self, url: opened.append(url))
    monkeypatch.setattr(app, "notify", Mock())

    app.action_view_traces()

    assert opened == [opened_url]


def test_deploy_button_click_records_telemetry() -> None:
    app = CrewRunApp()
    app._status = "completed"
    app._crew_result = object()
    app._telemetry = Mock()
    app._unsubscribe = lambda: None  # type: ignore[method-assign]
    exits: list[object] = []
    app.exit = lambda result: exits.append(result)  # type: ignore[method-assign]

    app.on_button_pressed(SimpleNamespace(button=SimpleNamespace(id="btn-deploy")))

    app._telemetry.feature_usage_span.assert_called_once_with("cli_usage:deploy")
    assert app._want_deploy is True
    assert exits == [app._crew_result]


def test_evaluate_button_evaluates_here_and_does_not_leave(monkeypatch) -> None:
    """The evaluation takes minutes, has a link worth showing and a verdict
    worth reading. Sending somebody to a bare terminal to wait for them is the
    worst of both, so it runs on this screen — and it names THIS app's
    execution, not whichever run finished last in the project."""
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    app.exit = lambda result=None: pytest.fail("the app must stay open")  # type: ignore[method-assign]
    started: list[str] = []
    monkeypatch.setattr(
        CrewRunApp, "_evaluate_worker", lambda self, execution_id: started.append(execution_id)
    )
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: uuid == "run-this-app")

    app.on_button_pressed(SimpleNamespace(button=SimpleNamespace(id="btn-eval")))

    app._telemetry.feature_usage_span.assert_called_once_with("cli_usage:evaluate")
    assert started == ["run-this-app"]
    assert app._evaluation == {"state": "starting", "execution_id": "run-this-app"}


def test_the_button_spins_while_it_evaluates_and_still_opens_the_report(
    monkeypatch,
) -> None:
    """A label that never moves reads as a screen that has stopped — and the
    report page is where the progress is, so the button stays pressable."""
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    monkeypatch.setattr(CrewRunApp, "_evaluate_worker", lambda self, execution_id: None)
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: True)
    labels: list[str] = []
    button = SimpleNamespace(label="Evaluate", disabled=False)
    monkeypatch.setattr(CrewRunApp, "query_one", lambda self, *a: button)
    monkeypatch.setattr(CrewRunApp, "_open_report", lambda self, url: None)

    app.action_evaluate_crew()
    labels.append(str(button.label))
    app._frame += 1
    app._refresh_eval_button()
    labels.append(str(button.label))

    assert all(label.endswith("Evaluating…") for label in labels)
    assert labels[0] != labels[1]  # it moves
    assert button.disabled is False  # and it is not a dead button

    app._evaluation_started({"id": "ev-1", "url": "https://optimize.example/e/1"})
    app._evaluation_finished({"status": "done", "verdict": {"gate": "passed"}})
    assert str(button.label) == "Open eval report"


@pytest.mark.parametrize("process", ["this process", "a child process"])
@pytest.mark.parametrize("open_report", [True, False])
def test_the_app_opens_the_report_unless_crewai_eval_said_no_open(
    monkeypatch, process, open_report
) -> None:
    """`crewai eval --no-open` with nothing traced: the app that runs the crew
    and evaluates it leaves the browser alone, in this process or in a child
    that only has the token file; without the flag it opens the report."""
    opened: list[str] = []
    monkeypatch.setattr(CrewRunApp, "_open_report", lambda self, url: opened.append(url))
    monkeypatch.setattr(CrewRunApp, "_refresh_eval_button", lambda self: None)

    with crew_run_tui.evaluating_after_run(open_report=open_report):
        token = crew_run_tui._AUTO_EVAL.set(None) if process == "a child process" else None
        try:
            app = CrewRunApp()
        finally:
            if token is not None:
                crew_run_tui._AUTO_EVAL.reset(token)
    app._evaluation = {"state": "starting", "execution_id": "run-this-app"}
    app._evaluation_started({"id": "ev-1", "url": "https://optimize.example/e/1"})

    assert opened == (["https://optimize.example/e/1"] if open_report else [])
    assert app._evaluation["url"] == "https://optimize.example/e/1"  # still on screen


def test_an_app_nobody_opened_for_an_evaluation_opens_the_report(monkeypatch) -> None:
    """The run app's own Evaluate, after `crewai run`: unchanged."""
    opened: list[str] = []
    monkeypatch.setattr(CrewRunApp, "_open_report", lambda self, url: opened.append(url))
    monkeypatch.setattr(CrewRunApp, "_refresh_eval_button", lambda self: None)
    app = CrewRunApp()
    app._evaluation = {"state": "starting", "execution_id": "run-this-app"}

    app._evaluation_started({"id": "ev-1", "url": "https://optimize.example/e/1"})

    assert opened == ["https://optimize.example/e/1"]


def test_pressing_evaluate_again_opens_the_report_it_already_made(monkeypatch) -> None:
    """One evaluation per run: the second press is somebody looking for the
    report, not asking to pay for another."""
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    app._evaluation = {"state": "done", "url": "https://optimize.example/e/1"}
    monkeypatch.setattr(
        CrewRunApp, "_evaluate_worker", lambda self, execution_id: pytest.fail("evaluated twice")
    )
    opened: list[str] = []
    monkeypatch.setattr(CrewRunApp, "_open_report", lambda self, url: opened.append(url))

    app.on_button_pressed(SimpleNamespace(button=SimpleNamespace(id="btn-eval")))

    assert opened == ["https://optimize.example/e/1"]
    app._telemetry.feature_usage_span.assert_not_called()


def test_an_evaluation_that_stopped_can_be_tried_again(monkeypatch) -> None:
    """A timeout or a 502 is worth another press, and the run is still there to
    grade — only a finished one sends the reader to its report instead."""
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    app._evaluation = {"state": "failed", "error": "AMP answered 502."}
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: True)
    started: list[str] = []
    monkeypatch.setattr(
        CrewRunApp,
        "_evaluate_worker",
        lambda self, execution_id: started.append(execution_id),
    )

    app.action_evaluate_crew()

    assert started == ["run-this-app"]


def test_a_login_that_cannot_be_read_is_shown_on_screen(monkeypatch, tmp_path) -> None:
    """A credential that exists but cannot be read stops the evaluation, and
    the sentence has to reach the screen: printing it would land under the
    layout, and exiting would take it away."""
    monkeypatch.chdir(tmp_path)  # a stopped evaluation is noted in .crewai/
    from crewai_cli.experimental import eval_crew

    app = CrewRunApp()
    app._evaluation = {"state": "starting"}
    monkeypatch.setattr(
        CrewRunApp, "call_from_thread", lambda self, handler, *args: handler(*args)
    )

    def broken_store():
        raise OSError("permission denied")

    monkeypatch.setattr(eval_crew, "get_auth_token", broken_store)

    app._evaluate_now("run-this-app")

    assert app._evaluation["state"] == "failed"
    assert "Could not read the saved login" in app._evaluation["error"]
    assert "crewai login" in app._evaluation["error"]


def test_an_exit_with_no_reason_says_that_rather_than_its_code(monkeypatch, tmp_path) -> None:
    """Nothing on this path should exit any more, but an exit carries a code
    and `1` on screen is not an answer."""
    monkeypatch.chdir(tmp_path)  # a stopped evaluation is noted in .crewai/
    app = CrewRunApp()
    app._evaluation = {"state": "starting"}
    monkeypatch.setattr(
        CrewRunApp, "call_from_thread", lambda self, handler, *args: handler(*args)
    )
    monkeypatch.setattr(
        "crewai_cli.experimental.eval_crew.evaluate_run",
        Mock(side_effect=SystemExit(1)),
    )

    app._evaluate_now("run-this-app")

    assert app._evaluation["state"] == "failed"
    assert app._evaluation["error"] == (
        "The evaluation stopped without saying why (exit 1)."
    )


def test_the_evaluation_shows_its_link_its_progress_and_its_verdict() -> None:
    """Everything the reader came for is on the run's own screen."""
    app = CrewRunApp()
    app._evaluation = {"state": "starting"}
    app._evaluation_started({"id": "ev-1", "url": "https://optimize.example/e/1"})
    app._open_report = lambda url: None  # type: ignore[method-assign]

    line = Text()
    app._append_evaluation(line)
    assert "Evaluating this run" in line.plain
    assert "https://optimize.example/e/1" in line.plain

    app._evaluation_progress({"events": [{"data": {"subject": "the final output", "planned": 9}}]})
    line = Text()
    app._append_evaluation(line)
    assert "judged 1 of 9" in line.plain

    app._evaluation_finished(
        {"status": "done", "verdict": {"gate": "passed", "grades": {"goal": 5, "tools": None}}}
    )
    line = Text()
    app._append_evaluation(line)
    assert "Goal gate PASSED" in line.plain
    assert "goal 5/5" in line.plain and "tools —/5" in line.plain
    assert "https://optimize.example/e/1" in line.plain


def test_an_evaluation_that_stopped_says_so_where_it_was_running() -> None:
    app = CrewRunApp()
    app._evaluation = {"state": "running", "url": "https://optimize.example/e/1"}
    app._evaluation_failed("AMP answered 404 for run x.")

    line = Text()
    app._append_evaluation(line)
    assert "Evaluation stopped" in line.plain
    assert "AMP answered 404 for run x." in line.plain


@pytest.mark.parametrize("why", ["not traced at all", "another run replaced the record"])
def test_evaluate_on_a_run_that_was_not_traced_runs_it_again_traced(monkeypatch, why) -> None:
    """A run with no session of its own, or whose trace never reached AMP, has
    nothing to grade — and a record naming a DIFFERENT run is not evidence that
    this one was traced. Tracing is on for the project, so nothing is asked:
    the app closes and the run happens again, traced, and is evaluated
    (`run_crew._chain_traced_rerun`)."""
    # tracing not turned off (the suite's `.env.test` turns it off), and on
    monkeypatch.delenv("CREWAI_TRACING_ENABLED", raising=False)
    # the run traces to this machine's own AMP (`.env.test` names a fake one)
    monkeypatch.delenv("CREWAI_PLUS_URL", raising=False)
    # A token the project's `.env` brought (a conversational flow loads it with
    # `load_dotenv`) does not decide anything: only the AMP the run traces to.
    monkeypatch.setenv("CREWAI_USER_PAT", "the-projects-own")
    monkeypatch.setattr("crewai_core.user_data.is_tracing_enabled", lambda: True)
    app = CrewRunApp()
    app._status = "completed"
    app._crew_result = object()
    app._telemetry = Mock()
    app._execution_uuid = None if why == "not traced at all" else "run-this-app"
    app._unsubscribe = lambda: None  # type: ignore[method-assign]
    app.notify = lambda *a, **k: pytest.fail("no notice: it just runs again")  # type: ignore[method-assign]
    exits: list[object] = []
    app.exit = lambda result=None: exits.append(result)  # type: ignore[method-assign]
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: False)

    app.action_evaluate_crew()

    assert app._want_traced_rerun is True
    assert exits == [app._crew_result]
    assert app._evaluation is None


def test_a_run_crewai_eval_started_is_traced_with_nobody_at_the_screen(
    monkeypatch, tmp_path
) -> None:
    """The run `crewai eval` started to grade: running the command was the yes,
    whatever the terminal, the suite or the project's `.env` say."""
    utils = "crewai.events.listeners.tracing.utils"
    monkeypatch.setattr(f"{utils}._is_test_environment", lambda: True)
    monkeypatch.setattr(f"{utils}._is_interactive_terminal", lambda: False)
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    app = CrewRunApp()

    assert app._tracing_was_asked_for() is False
    with crew_run_tui.evaluating_after_run():
        assert app._tracing_was_asked_for() is True
    assert app._tracing_was_asked_for() is False


def test_the_token_this_app_sets_is_the_one_crewais_tracing_reads(
    monkeypatch, tmp_path
) -> None:
    """The run app keeps its own copy of the handshake (it also runs against a
    project's older crewai-core), so the two are pinned to one variable and one
    folder: a run `crewai eval` started is approved for upload in the child."""
    from crewai_core import eval_handshake

    monkeypatch.undo()  # the real folders, not the per-test ones
    assert crew_run_tui._AWAITING_EVAL_ENV == eval_handshake.AWAITING_ENV
    assert crew_run_tui._awaiting_dir() == eval_handshake.awaiting_dir()
    # both pinned to the account's home: a `.env` moving HOME moves neither
    monkeypatch.setenv("HOME", str(tmp_path / "planted-home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "planted-data"))
    assert crew_run_tui._awaiting_dir() == eval_handshake.awaiting_dir()
    assert not str(eval_handshake.awaiting_dir()).startswith(str(tmp_path))

    folder = tmp_path / "eval-awaiting"
    monkeypatch.setattr(crew_run_tui, "_awaiting_dir", lambda: folder)
    monkeypatch.setattr(eval_handshake, "awaiting_dir", lambda: folder)
    assert eval_handshake.run_awaited_by_evaluation() is False
    with crew_run_tui.evaluating_after_run(
        trusted_amp_origins=["https://app.crewai.com"], tracing_turned_on=True
    ):
        assert eval_handshake.awaited_evaluation() == {
            "trusted_amp_origins": ["https://app.crewai.com"],
            "tracing_turned_on": True,
            "open_report": True,
        }
    assert eval_handshake.run_awaited_by_evaluation() is False


@pytest.mark.parametrize(
    "opened_for", ["an evaluation that turned tracing on", "an evaluation", "nothing"]
)
def test_the_app_says_where_the_trace_goes_only_when_its_evaluation_turned_tracing_on(
    monkeypatch, opened_for
) -> None:
    """Said once, plainly, the time the yes is inferred and tracing turned on
    for the project; after that the project traces and nothing more is said."""
    notices: list[tuple[str, dict[str, object]]] = []

    def mount() -> None:
        app = CrewRunApp()
        app._subscribe = lambda: None  # type: ignore[method-assign]
        app.set_interval = lambda *a, **k: None  # type: ignore[method-assign]
        app.notify = lambda message, **kwargs: notices.append((message, kwargs))  # type: ignore[method-assign]
        app.on_mount()

    if opened_for == "nothing":
        mount()
    else:
        with crew_run_tui.evaluating_after_run(
            tracing_turned_on=opened_for == "an evaluation that turned tracing on"
        ):
            mount()

    if opened_for == "an evaluation that turned tracing on":
        assert notices == [
            (
                "Tracing is now on for this project, so this run can be evaluated: "
                "its trace is sent to CrewAI AMP, which grades it.",
                {"title": "Evaluate", "timeout": 10},
            )
        ]
    else:
        assert notices == []


def test_the_windows_data_folder_is_crewai_cores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crewai_core import paths

    monkeypatch.setattr(paths, "user_data_dir", lambda app: f"core/{app}")

    assert crew_run_tui._windows_data_dir() == "core/crewai"


def test_the_windows_data_folder_survives_an_older_crewai_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A project's crewai-core from before ``user_data_dir`` still ships appdirs,
    which found the same folder."""
    import appdirs
    from crewai_core import paths

    monkeypatch.delattr(paths, "user_data_dir")

    assert crew_run_tui._windows_data_dir() == appdirs.user_data_dir(
        "crewai", "CrewAI"
    )


def test_a_child_app_reads_the_note_off_the_token_file(monkeypatch) -> None:
    """In a child process there is no holder: the file the command wrote says it."""
    notices: list[str] = []
    with crew_run_tui.evaluating_after_run(tracing_turned_on=True):
        token = crew_run_tui._AUTO_EVAL.set(None)  # as a child process sees it
        try:
            app = CrewRunApp()
            app.notify = lambda message, **kwargs: notices.append(message)  # type: ignore[method-assign]
            app._say_this_run_will_be_evaluated()
        finally:
            crew_run_tui._AUTO_EVAL.reset(token)

    assert notices == [crew_run_tui.EVALUATION_NOTICE]


def test_a_crew_that_sets_tracing_false_is_never_told_its_trace_is_sent() -> None:
    notices: list[str] = []
    with crew_run_tui.evaluating_after_run(tracing_turned_on=True):
        app = CrewRunApp()
        app._crew = SimpleNamespace(tracing=False)
        app.notify = lambda message, **kwargs: notices.append(message)  # type: ignore[method-assign]
        app._say_this_run_will_be_evaluated()

    assert notices == []


@pytest.mark.parametrize("what", ["crew", "flow"])
def test_evaluate_on_a_run_that_sets_tracing_false_says_why_and_runs_nothing(
    monkeypatch, what
) -> None:
    """Running it again could not make a trace: nothing to pay for."""
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    if what == "crew":
        app._crew = SimpleNamespace(tracing=False)
    else:
        app._flow = SimpleNamespace(tracing=False)
    app.exit = lambda result=None: pytest.fail("nothing to run again")  # type: ignore[method-assign]
    notices: list[tuple[str, dict[str, object]]] = []
    app.notify = lambda message, **kwargs: notices.append((message, kwargs))  # type: ignore[method-assign]
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: False)

    app.action_evaluate_crew()

    message, kwargs = notices[0]
    assert "sets tracing=False, so its runs are not traced and cannot be evaluated" in message
    assert kwargs["severity"] == "warning" and app._want_traced_rerun is False


def test_tracing_asked_for_reads_the_declaration_but_keeps_the_other_guards(
    monkeypatch,
) -> None:
    """The ContextVar is set where the crew is CONSTRUCTED, not on the worker
    thread that later asks — but an app with nobody in front of it is still
    nobody's yes."""
    utils = "crewai.events.listeners.tracing.utils"
    monkeypatch.setattr(f"{utils}._is_test_environment", lambda: False)
    monkeypatch.setattr(f"{utils}._is_interactive_terminal", lambda: True)
    app = CrewRunApp()
    app._crew = SimpleNamespace(tracing=True)

    assert app._tracing_was_asked_for() is True
    assert app._request_trace_consent() is True

    app._crew = SimpleNamespace(tracing=None)
    assert app._tracing_was_asked_for() is False

    # embedded, redirected, or under test: the declaration is not a person
    app._crew = SimpleNamespace(tracing=True)
    monkeypatch.setattr(f"{utils}._is_interactive_terminal", lambda: False)
    assert app._tracing_was_asked_for() is False
    monkeypatch.setattr(f"{utils}._is_interactive_terminal", lambda: True)
    monkeypatch.setattr(f"{utils}._is_test_environment", lambda: True)
    assert app._tracing_was_asked_for() is False


def test_a_run_started_for_an_evaluation_evaluates_it_here(monkeypatch) -> None:
    """`crewai eval` runs the crew when nothing is traced. The evaluation it
    came for starts on this screen when the run ends — the app does not close
    and leave somebody in a bare terminal watching for a link."""
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: True)
    started: list[str] = []
    monkeypatch.setattr(
        CrewRunApp,
        "_evaluate_worker",
        lambda self, execution_id: started.append(execution_id),
    )
    with crew_run_tui.evaluating_after_run() as watched:
        app = CrewRunApp()
        app._execution_uuid = "run-this-app"
        app.exit = lambda result=None: pytest.fail("the app must stay open")  # type: ignore[method-assign]

        app._evaluate_if_one_is_waiting()

    assert started == ["run-this-app"]
    assert watched["execution_id"] == "run-this-app"


def test_a_child_process_run_reads_the_waiting_evaluation_off_its_environment(
    monkeypatch,
) -> None:
    """A project's crew runs through `uv run …`, so the app is in another
    process — the one thing that crosses is the environment the command passed
    it."""
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: True)
    started: list[str] = []
    monkeypatch.setattr(
        CrewRunApp,
        "_evaluate_worker",
        lambda self, execution_id: started.append(execution_id),
    )

    def the_child() -> None:
        # a fresh context: that variable, and nothing this process holds in memory
        assert crew_run_tui._AUTO_EVAL.get() is None
        app = CrewRunApp()
        app._execution_uuid = "run-in-the-child"
        app.exit = lambda result=None: pytest.fail("the app must stay open")  # type: ignore[method-assign]
        app._evaluate_if_one_is_waiting()

    with crew_run_tui.evaluating_after_run():
        contextvars.Context().run(the_child)

    assert started == ["run-in-the-child"]


@pytest.mark.parametrize("value", ["1", "true", "0" * 32])
def test_a_project_env_cannot_say_an_evaluation_is_waiting(monkeypatch, value) -> None:
    """The child loads the project's `.env` over its environment. A value the
    command did not mint — with no token file behind it — is no handshake, so
    a plain `crewai run` never starts an evaluation on its own."""
    monkeypatch.setenv("CREWAI_EVAL_AWAITING_RUN", value)

    assert crew_run_tui._an_evaluation_is_waiting() is None


def test_a_non_utf8_token_file_says_no_evaluation_is_waiting(
    monkeypatch, tmp_path
) -> None:
    """A token file we cannot decode carries no handshake: the child reports no
    evaluation waiting instead of crashing, and a readable file still counts."""
    monkeypatch.setattr(crew_run_tui, "_awaiting_dir", lambda: tmp_path)
    token = "a" * 32
    (tmp_path / token).write_bytes(b'{"tracing_turned_on": "caf\xe9"}')
    monkeypatch.setenv("CREWAI_EVAL_AWAITING_RUN", token)

    assert crew_run_tui._an_evaluation_is_waiting() is None

    (tmp_path / token).write_text('{"tracing_turned_on": true}', encoding="utf-8")
    said = crew_run_tui._an_evaluation_is_waiting()
    assert said is not None
    assert said["tracing_turned_on"] == "true"


def test_the_token_stops_counting_when_the_command_is_done(monkeypatch) -> None:
    with crew_run_tui.evaluating_after_run():
        passed = crew_run_tui.os.environ["CREWAI_EVAL_AWAITING_RUN"]

    monkeypatch.setenv("CREWAI_EVAL_AWAITING_RUN", passed)
    assert crew_run_tui._an_evaluation_is_waiting() is None


def test_a_run_with_no_trace_says_so_instead_of_evaluating(monkeypatch) -> None:
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: False)
    marked: list[str | None] = []
    monkeypatch.setattr(
        "crewai_cli.experimental.eval_crew.record_evaluation_outcome", marked.append
    )
    monkeypatch.setattr(
        CrewRunApp,
        "_evaluate_worker",
        lambda self, execution_id: pytest.fail("nothing to grade"),
    )
    with crew_run_tui.evaluating_after_run() as watched:
        app = CrewRunApp()
        app._execution_uuid = "run-this-app"
        notices: list[str] = []
        app.notify = lambda message, **kwargs: notices.append(message)  # type: ignore[method-assign]

        app._evaluate_if_one_is_waiting()

    assert watched["execution_id"] is None
    assert "not traced" in notices[0]
    # and the command waiting behind the screen is told, since it cannot see it
    assert marked == [None]


def test_a_run_that_failed_is_still_evaluated(monkeypatch) -> None:
    """Where a run went wrong is what somebody asking for an evaluation wants
    to know, and the trace it exported is still there."""
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: True)
    started: list[str] = []
    monkeypatch.setattr(
        CrewRunApp,
        "_evaluate_worker",
        lambda self, execution_id: started.append(execution_id),
    )
    with crew_run_tui.evaluating_after_run():
        app = CrewRunApp()
        app._status = "failed"
        app._execution_uuid = "the-run-that-broke"

        app._evaluate_if_one_is_waiting()

    assert started == ["the-run-that-broke"]


def test_a_run_nobody_is_waiting_on_evaluates_nothing() -> None:
    app = CrewRunApp()
    app.exit = lambda result=None: pytest.fail("the app must stay open")  # type: ignore[method-assign]

    app._evaluate_if_one_is_waiting()

    assert app._evaluation is None


def test_evaluate_before_completion_records_nothing() -> None:
    app = CrewRunApp()
    app._status = "running"
    app._telemetry = Mock()

    app.action_evaluate_crew()

    app._telemetry.feature_usage_span.assert_not_called()
    assert app._evaluation is None


def test_conversation_turn_done_records_assistant_message() -> None:
    class RawResult:
        raw = "hello from the flow"

    app = CrewRunApp(conversational=True)
    app._conversation_turn_in_progress = True
    app._enable_conversation_input = lambda: None  # type: ignore[method-assign]
    app._tick = lambda: None  # type: ignore[method-assign]
    app._scroll_to_result = lambda: None  # type: ignore[method-assign]

    app._on_conversation_turn_done(RawResult())

    assert app._conversation_messages == [("assistant", "hello from the flow")]
    assert app._conversation_turn_in_progress is False
    assert app._status == "chatting"
    assert isinstance(app._crew_result, RawResult)


@pytest.mark.asyncio
async def test_a_slow_chat_turn_shows_how_long_it_has_waited() -> None:
    app = CrewRunApp(crew_name="Demo", conversational=True)

    async with app.run_test(size=(100, 40)):
        app._tick_timer.stop()
        app._conversation_turn_in_progress = True

        def header() -> str:
            app._tick()
            return str(app.query_one("#task-header", Static).content)

        app._conversation_turn_started = time.time() - 7
        assert "7s" in header()
        assert "Still working" not in header()

        app._conversation_turn_started = time.time() - 65
        shown = header()
        assert "1:05" in shown
        assert "Still working. Press q to quit." in shown
        assert "1:05" in str(app.query_one("#sidebar-content", Static).content)


@pytest.mark.asyncio
@pytest.mark.parametrize("defer_trace_finalization", [False, True])
async def test_conversation_input_submits_turn(defer_trace_finalization) -> None:
    from crewai.flow import ConversationState, Flow, listen

    calls = []

    class FakeFlow(Flow[ConversationState]):
        conversational = True

        def stream_turn(self, message: str, **kwargs):
            calls.append((message, kwargs))
            return super().stream_turn(message, **kwargs)

        @listen("converse")
        def converse_turn(self) -> str:
            return f"reply: {self.state.current_user_message}"

    app = CrewRunApp(crew_name="Demo", conversational=True)
    app._flow = FakeFlow()
    app._conversation_defer_trace_finalization = defer_trace_finalization
    app._conversation_turn_kwargs = {"session_id": "session-1"}
    app._conversation_exit_commands = {"bye"}

    async with app.run_test() as pilot:
        assert app._flow.defer_trace_finalization is defer_trace_finalization
        for message in ("hi", "again"):
            app.query_one("#conversation-input").value = message
            await pilot.press("enter")
            for _ in range(50):
                await pilot.pause(0.05)
                if app._conversation_messages[-1:] == [("assistant", f"reply: {message}")]:
                    break
        app.query_one("#conversation-input").value = "bye"
        await pilot.press("enter")

    assert app._conversation_messages == [
        ("user", "hi"),
        ("assistant", "reply: hi"),
        ("user", "again"),
        ("assistant", "reply: again"),
    ]
    assert calls == [
        ("hi", {"session_id": "session-1", "stream": None}),
        ("again", {"session_id": "session-1", "stream": None}),
    ]
    assert app._flow.defer_trace_finalization is False


def test_plan_step_status_updates_only_the_explicit_step() -> None:
    app = _app_with_plan()

    app._set_plan_step_status(2, "done")

    assert app._plan_step_status == {
        1: "pending",
        2: "done",
        3: "pending",
    }


def test_step_observation_events_update_the_explicit_step() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        future = crewai_event_bus.emit(
            None,
            StepObservationStartedEvent(
                agent_role="Agent",
                step_number=2,
                step_description="Second",
            ),
        )
        if future:
            future.result(timeout=5)

        assert app._plan_step_status == {
            1: "pending",
            2: "active",
            3: "pending",
        }

        future = crewai_event_bus.emit(
            None,
            StepObservationCompletedEvent(
                agent_role="Agent",
                step_number=2,
                step_description="Second",
                step_completed_successfully=True,
            ),
        )
        if future:
            future.result(timeout=5)
    finally:
        app._unsubscribe()

    assert app._plan_step_status == {
        1: "pending",
        2: "done",
        3: "pending",
    }


def test_plan_step_lifecycle_events_update_the_explicit_step() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            PlanStepStartedEvent(
                agent_role="Agent",
                step_number=2,
                step_description="Second",
            )
        )

        assert app._plan_step_status == {
            1: "pending",
            2: "active",
            3: "pending",
        }

        _emit_event(
            PlanStepCompletedEvent(
                agent_role="Agent",
                step_number=2,
                step_description="Second",
                success=True,
                result="done",
            )
        )
    finally:
        app._unsubscribe()

    assert app._plan_step_status == {
        1: "pending",
        2: "done",
        3: "pending",
    }


def test_failed_plan_step_lifecycle_event_marks_exact_step_failed() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            PlanStepCompletedEvent(
                agent_role="Agent",
                step_number=2,
                step_description="Second",
                success=False,
                error="Step failed",
            )
        )
    finally:
        app._unsubscribe()

    assert app._plan_step_status == {
        1: "pending",
        2: "failed",
        3: "pending",
    }


def test_tool_usage_events_do_not_advance_plan_steps() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        future = crewai_event_bus.emit(
            None,
            ToolUsageStartedEvent(tool_name="search", tool_args={"query": "CrewAI"}),
        )
        if future:
            future.result(timeout=5)

        now = datetime.now()
        future = crewai_event_bus.emit(
            None,
            ToolUsageFinishedEvent(
                tool_name="search",
                tool_args={"query": "CrewAI"},
                started_at=now,
                finished_at=now,
                output="result",
            ),
        )
        if future:
            future.result(timeout=5)
    finally:
        app._unsubscribe()

    assert app._plan_step_status == {
        1: "pending",
        2: "pending",
        3: "pending",
    }


def test_next_tool_does_not_mark_unfinished_tool_successful() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            ToolUsageStartedEvent(tool_name="search", tool_args={"query": "CrewAI"}),
        )
        _emit_event(
            ToolUsageStartedEvent(tool_name="scrape", tool_args={"url": "https://x"}),
        )
    finally:
        app._unsubscribe()

    assert app._log_entries[0]["status"] == "timeout"
    assert app._log_entries[0]["result"] is None
    assert app._log_entries[0]["error"] == (
        "No result received before the next tool started"
    )
    assert app._log_entries[1]["status"] == "running"
    assert app._plan_step_status == {
        1: "pending",
        2: "pending",
        3: "pending",
    }


def test_internal_reasoning_function_call_is_hidden_from_activity_log() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        future = crewai_event_bus.emit(
            None,
            ToolUsageStartedEvent(
                tool_name="create_reasoning_plan",
                tool_args={"plan": "Plan", "steps": [], "ready": True},
            ),
        )
        if future:
            future.result(timeout=5)

        now = datetime.now()
        future = crewai_event_bus.emit(
            None,
            ToolUsageFinishedEvent(
                tool_name="create_reasoning_plan",
                tool_args={"plan": "Plan", "steps": [], "ready": True},
                started_at=now,
                finished_at=now,
                output='{"plan":"Plan","steps":[],"ready":true}',
            ),
        )
        if future:
            future.result(timeout=5)

        future = crewai_event_bus.emit(
            None,
            ToolUsageErrorEvent(
                tool_name="create_reasoning_plan",
                tool_args={"plan": "Plan", "steps": [], "ready": True},
                error="internal planning fallback",
            ),
        )
        if future:
            future.result(timeout=5)
    finally:
        app._unsubscribe()

    assert app._log_entries == []
    assert app._current_task_steps == []


def test_memory_save_events_are_shown_in_activity_log() -> None:
    app = _app_with_plan()
    app._current_task_idx = 1
    app._subscribe()
    try:
        _emit_event(
            MemorySaveStartedEvent(
                value="2 memories (background)",
                metadata={},
                source_type="unified_memory",
            )
        )
        _emit_event(
            MemorySaveCompletedEvent(
                value="2 memories saved",
                metadata={},
                save_time_ms=123,
                source_type="unified_memory",
            )
        )
    finally:
        app._unsubscribe()

    assert len(app._log_entries) == 1
    assert app._log_entries[0]["tool_name"] == "memory_save"
    assert app._log_entries[0]["status"] == "success"
    assert app._log_entries[0]["args"] == "2 memories (background)"
    assert app._log_entries[0]["result"] == "2 memories saved"
    assert app._log_entries[0]["error"] is None
    assert app._log_entries[0]["duration"] == 0.123
    assert app._log_entries[0]["task_idx"] == 1


def test_nested_memory_save_event_is_hidden_for_save_to_memory_tool() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        tool_args = {"contents": ["Fact to remember."]}
        _emit_event(
            ToolUsageStartedEvent(
                tool_name="save_to_memory",
                tool_args=tool_args,
            )
        )
        _emit_event(
            MemorySaveStartedEvent(
                value="Fact to remember.",
                metadata={},
                source_type="unified_memory",
            )
        )
        _emit_event(
            MemorySaveCompletedEvent(
                value="Fact to remember.",
                metadata={},
                save_time_ms=123,
                source_type="unified_memory",
            )
        )
        now = datetime.now()
        _emit_event(
            ToolUsageFinishedEvent(
                tool_name="save_to_memory",
                tool_args=tool_args,
                started_at=now,
                finished_at=now,
                output="Saved to memory.",
            )
        )
    finally:
        app._unsubscribe()

    assert len(app._log_entries) == 1
    assert app._log_entries[0]["tool_name"] == "save_to_memory"
    assert app._log_entries[0]["status"] == "success"
    assert app._log_entries[0]["result"] == "Saved to memory."


def test_memory_save_failure_is_shown_in_activity_log() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            MemorySaveStartedEvent(
                value="background save",
                metadata={},
                source_type="unified_memory",
            )
        )
        _emit_event(
            MemorySaveFailedEvent(
                value="background save",
                metadata={},
                error="embedding connection failed",
                source_type="unified_memory",
            )
        )
    finally:
        app._unsubscribe()

    assert app._log_entries[0]["tool_name"] == "memory_save"
    assert app._log_entries[0]["status"] == "error"
    assert app._log_entries[0]["error"] == "embedding connection failed"
    assert app._log_expanded == {0}


def test_memory_save_completion_updates_timed_out_row() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            MemorySaveStartedEvent(
                value="9 memories (background)",
                metadata={},
                source_type="unified_memory",
            )
        )

        app._log_entries[0]["status"] = "timeout"
        app._log_entries[0]["error"] = "No result received before crew completed"
        app._log_entries[0]["duration"] = 8.3

        _emit_event(
            MemorySaveCompletedEvent(
                value="9 memories saved",
                metadata={},
                save_time_ms=8300,
                source_type="unified_memory",
            )
        )
    finally:
        app._unsubscribe()

    assert len(app._log_entries) == 1
    assert app._log_entries[0]["tool_name"] == "memory_save"
    assert app._log_entries[0]["status"] == "success"
    assert app._log_entries[0]["result"] == "9 memories saved"
    assert app._log_entries[0]["error"] is None
    assert app._log_entries[0]["duration"] == 8.3


def test_memory_save_completion_with_unmatched_id_does_not_update_running_row() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            MemorySaveStartedEvent(
                value="first background save",
                metadata={},
                source_type="unified_memory",
                parent_event_id="manual-parent",
            )
        )
        _emit_event(
            MemorySaveStartedEvent(
                value="second background save",
                metadata={},
                source_type="unified_memory",
                parent_event_id="manual-parent",
            )
        )

        _emit_event(
            MemorySaveCompletedEvent(
                value="orphan save completed",
                metadata={},
                save_time_ms=2800,
                source_type="unified_memory",
                parent_event_id="manual-parent",
                started_event_id="missing-memory-save-start",
            )
        )
    finally:
        app._unsubscribe()

    assert [entry["status"] for entry in app._log_entries] == [
        "running",
        "running",
        "success",
    ]
    assert app._log_entries[0]["args"] == "first background save"
    assert app._log_entries[1]["args"] == "second background save"
    assert app._log_entries[2]["result"] == "orphan save completed"
    assert app._log_entries[2]["started_event_id"] == "missing-memory-save-start"


def test_memory_save_failure_with_unmatched_id_does_not_update_running_row() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            MemorySaveStartedEvent(
                value="first background save",
                metadata={},
                source_type="unified_memory",
                parent_event_id="manual-parent",
            )
        )
        _emit_event(
            MemorySaveStartedEvent(
                value="second background save",
                metadata={},
                source_type="unified_memory",
                parent_event_id="manual-parent",
            )
        )

        _emit_event(
            MemorySaveFailedEvent(
                value="orphan save failed",
                metadata={},
                error="embedding connection failed",
                source_type="unified_memory",
                parent_event_id="manual-parent",
                started_event_id="missing-memory-save-start",
            )
        )
    finally:
        app._unsubscribe()

    assert [entry["status"] for entry in app._log_entries] == [
        "running",
        "running",
        "error",
    ]
    assert app._log_entries[0]["args"] == "first background save"
    assert app._log_entries[1]["args"] == "second background save"
    assert app._log_entries[2]["args"] == "orphan save failed"
    assert app._log_entries[2]["error"] == "embedding connection failed"
    assert app._log_entries[2]["started_event_id"] == "missing-memory-save-start"
    assert app._log_expanded == {2}


def test_memory_save_completion_without_id_does_not_update_stale_row() -> None:
    app = _app_with_plan()
    now = time.time()
    app._log_entries = [
        {
            "tool_name": "memory_save",
            "status": "running",
            "args": "current background save",
            "result": None,
            "error": None,
            "start_time": now,
            "duration": None,
            "task_idx": 1,
        },
        {
            "tool_name": "memory_save",
            "status": "success",
            "args": "stale background save",
            "result": "stale save completed",
            "error": None,
            "start_time": now - 10,
            "duration": 1.0,
            "task_idx": 1,
        },
    ]

    app._subscribe()
    try:
        _emit_event(
            MemorySaveCompletedEvent(
                value="current save completed",
                metadata={},
                save_time_ms=2800,
                source_type="unified_memory",
                parent_event_id="manual-parent",
            )
        )
    finally:
        app._unsubscribe()

    assert [entry["status"] for entry in app._log_entries] == [
        "success",
        "success",
    ]
    assert app._log_entries[0]["args"] == "current background save"
    assert app._log_entries[0]["result"] == "current save completed"
    assert app._log_entries[1]["args"] == "stale background save"
    assert app._log_entries[1]["result"] == "stale save completed"


def test_memory_save_failure_without_id_does_not_update_stale_row() -> None:
    app = _app_with_plan()
    now = time.time()
    app._log_entries = [
        {
            "tool_name": "memory_save",
            "status": "running",
            "args": "current background save",
            "result": None,
            "error": None,
            "start_time": now,
            "duration": None,
            "task_idx": 1,
        },
        {
            "tool_name": "memory_save",
            "status": "success",
            "args": "stale background save",
            "result": "stale save completed",
            "error": None,
            "start_time": now - 10,
            "duration": 1.0,
            "task_idx": 1,
        },
    ]

    app._subscribe()
    try:
        _emit_event(
            MemorySaveFailedEvent(
                value="current save failed",
                metadata={},
                error="embedding connection failed",
                source_type="unified_memory",
                parent_event_id="manual-parent",
            )
        )
    finally:
        app._unsubscribe()

    assert [entry["status"] for entry in app._log_entries] == ["error", "success"]
    assert app._log_entries[0]["args"] == "current background save"
    assert app._log_entries[0]["error"] == "embedding connection failed"
    assert app._log_entries[1]["args"] == "stale background save"
    assert app._log_entries[1]["result"] == "stale save completed"
    assert app._log_entries[1]["error"] is None
    assert app._log_expanded == {0}


def test_memory_save_payloads_are_truncated_in_activity_log() -> None:
    app = _app_with_plan()
    long_args = "a" * (_LOG_ARGS_TEXT_LIMIT + 10)
    long_result = "r" * (_LOG_RESULT_TEXT_LIMIT + 10)

    app._subscribe()
    try:
        _emit_event(
            MemorySaveStartedEvent(
                value=long_args,
                metadata={},
                source_type="unified_memory",
            )
        )
        _emit_event(
            MemorySaveCompletedEvent(
                value=long_result,
                metadata={},
                save_time_ms=8300,
                source_type="unified_memory",
            )
        )
    finally:
        app._unsubscribe()

    assert len(app._log_entries[0]["args"]) == _LOG_ARGS_TEXT_LIMIT
    assert app._log_entries[0]["args"].endswith(_LOG_TRUNCATION_SUFFIX)
    assert len(app._log_entries[0]["result"]) == _LOG_RESULT_TEXT_LIMIT
    assert app._log_entries[0]["result"].endswith(_LOG_TRUNCATION_SUFFIX)


def test_starting_next_tool_does_not_timeout_memory_save() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            MemorySaveStartedEvent(
                value="9 memories (background)",
                metadata={},
                source_type="unified_memory",
            )
        )
        _emit_event(
            ToolUsageStartedEvent(
                tool_name="read_website_content",
                tool_args={"url": "https://example.com"},
            )
        )
    finally:
        app._unsubscribe()

    assert app._log_entries[0]["tool_name"] == "memory_save"
    assert app._log_entries[0]["status"] == "running"
    assert app._log_entries[0]["error"] is None
    assert app._log_entries[1]["tool_name"] == "read_website_content"
    assert app._log_entries[1]["status"] == "running"


def test_tool_failure_does_not_override_successful_plan_step_completion() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            PlanStepStartedEvent(
                agent_role="Agent",
                step_number=1,
                step_description="First",
            )
        )
        _emit_event(
            ToolUsageStartedEvent(
                tool_name="search_the_internet_with_serper",
                tool_args={"search_query": "CrewAI release"},
                plan_step_number=1,
                plan_step_description="First",
            )
        )
        _emit_event(
            ToolUsageErrorEvent(
                tool_name="search_the_internet_with_serper",
                tool_args={"search_query": "CrewAI release"},
                plan_step_number=1,
                plan_step_description="First",
                error="No results",
            )
        )
        _emit_event(
            PlanStepCompletedEvent(
                agent_role="Agent",
                step_number=1,
                step_description="First",
                success=True,
                result="Recovered with another source",
            )
        )
    finally:
        app._unsubscribe()

    assert app._plan_step_status == {
        1: "done",
        2: "pending",
        3: "pending",
    }


def test_tool_event_step_metadata_is_stored_in_activity_log() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            ToolUsageStartedEvent(
                tool_name="search_the_internet_with_serper",
                tool_args={"search_query": "CrewAI release"},
                plan_step_number=2,
                plan_step_description="Second",
            )
        )
        now = datetime.now()
        _emit_event(
            ToolUsageFinishedEvent(
                tool_name="search_the_internet_with_serper",
                tool_args={"search_query": "CrewAI release"},
                plan_step_number=2,
                plan_step_description="Second",
                started_at=now,
                finished_at=now,
                output="Found official source",
            )
        )
    finally:
        app._unsubscribe()

    assert app._log_entries[0]["plan_step_number"] == 2
    assert app._plan_step_status == {
        1: "pending",
        2: "pending",
        3: "pending",
    }


def test_starting_next_tool_does_not_infer_plan_step_progress() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        _emit_event(
            ToolUsageStartedEvent(
                tool_name="search_the_internet_with_serper",
                tool_args={"search_query": "CrewAI release"},
            )
        )
        _emit_event(
            ToolUsageErrorEvent(
                tool_name="search_the_internet_with_serper",
                tool_args={"search_query": "CrewAI release"},
                error="No results",
            )
        )
        _emit_event(
            ToolUsageStartedEvent(
                tool_name="read_website_content",
                tool_args={"url": "https://example.com"},
            )
        )
    finally:
        app._unsubscribe()

    assert app._log_entries[0]["status"] == "error"
    assert app._log_entries[1]["status"] == "running"
    assert app._plan_step_status == {
        1: "pending",
        2: "pending",
        3: "pending",
    }


@pytest.mark.asyncio
async def test_crew_done_does_not_mark_unfinished_tool_successful() -> None:
    app = _app_with_plan()

    async with app.run_test(size=(100, 40)) as pilot:
        app._plan_step_status = {1: "failed", 2: "done", 3: "pending"}
        app._log_entries = [
            {
                "tool_name": "search",
                "status": "running",
                "args": '{"query": "CrewAI"}',
                "result": None,
                "error": None,
                "start_time": time.time() - 2,
                "duration": None,
                "task_idx": 1,
            }
        ]

        app._on_crew_done("final output")
        await pilot.pause()

    assert app._log_entries[0]["status"] == "timeout"
    assert app._log_entries[0]["result"] is None
    assert app._log_entries[0]["error"] == "No result received before crew completed"
    assert app._plan_step_status == {1: "failed", 2: "done", 3: "done"}


@pytest.mark.asyncio
async def test_flow_done_uses_flow_wording_for_unfinished_tool() -> None:
    # The shared completion handler reports "flow" (not "crew") in flow mode.
    app = CrewRunApp(crew_name="Demo Flow")
    app._flow = SimpleNamespace()

    async with app.run_test(size=(100, 40)) as pilot:
        app._log_entries = [
            {
                "tool_name": "search",
                "status": "running",
                "args": None,
                "result": None,
                "error": None,
                "start_time": time.time() - 2,
                "duration": None,
                "task_idx": 1,
            }
        ]
        app._on_crew_done("final output")
        await pilot.pause()

    assert app._log_entries[0]["error"] == "No result received before flow completed"


@pytest.mark.asyncio
async def test_crew_done_does_not_timeout_memory_save() -> None:
    app = _app_with_plan()

    async with app.run_test(size=(100, 40)) as pilot:
        app._log_entries = [
            {
                "tool_name": "memory_save",
                "status": "running",
                "args": "9 memories (background)",
                "result": None,
                "error": None,
                "start_time": time.time() - 8,
                "duration": None,
                "task_idx": 1,
            },
            {
                "tool_name": "search",
                "status": "running",
                "args": '{"query": "CrewAI"}',
                "result": None,
                "error": None,
                "start_time": time.time() - 2,
                "duration": None,
                "task_idx": 1,
            },
        ]

        app._on_crew_done("final output")
        await pilot.pause()

    assert app._log_entries[0]["status"] == "running"
    assert app._log_entries[0]["error"] is None
    assert app._log_entries[1]["status"] == "timeout"
    assert app._log_entries[1]["error"] == "No result received before crew completed"


async def _seconds_until_unsubscribed(
    app: CrewRunApp, pilot: Pilot[Any], since: float
) -> float:
    # Assert only a lower bound on the result: a loaded machine can make the
    # drain timer seconds late, but Textual fires it at most ~0.5ms early. The
    # 30s cap stays under the suite's --timeout=60 and costs only on failure.
    while app._event_handlers and time.monotonic() - since < 30:
        await pilot.pause(0.01)
    return time.monotonic() - since


@pytest.mark.asyncio
async def test_crew_done_keeps_memory_save_subscription_until_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "crewai_cli.crew_run_tui._MEMORY_SAVE_DRAIN_GRACE_SECONDS", 0.05
    )
    app = _app_with_plan()
    auto_unsubscribed = False

    async with app.run_test(size=(100, 40)) as pilot:
        try:
            assert app._event_handlers
            started_event = MemorySaveStartedEvent(
                value="9 memories (background)",
                metadata={},
                source_type="unified_memory",
            )
            _emit_event(started_event)

            app._on_crew_done("final output")
            await pilot.pause()

            assert app._log_entries[0]["status"] == "running"
            assert app._event_handlers

            completed_at = time.monotonic()
            _emit_event(
                MemorySaveCompletedEvent(
                    value="9 memories saved",
                    metadata={},
                    save_time_ms=8300,
                    source_type="unified_memory",
                    started_event_id=started_event.event_id,
                )
            )

            # The handler ran on the bus's thread and the app's loop has not
            # run since: only an unsubscribe the handler made itself shows here.
            assert app._event_handlers
            waited = await _seconds_until_unsubscribed(app, pilot, completed_at)
            auto_unsubscribed = not app._event_handlers
        finally:
            app._unsubscribe()

    assert app._log_entries[0]["tool_name"] == "memory_save"
    assert app._log_entries[0]["status"] == "success"
    assert app._log_entries[0]["result"] == "9 memories saved"
    assert app._log_entries[0]["error"] is None
    assert app._log_entries[0]["duration"] == 8.3
    assert auto_unsubscribed is True
    assert waited >= 0.045


@pytest.mark.asyncio
async def test_crew_done_waits_for_queued_memory_save_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "crewai_cli.crew_run_tui._MEMORY_SAVE_DRAIN_GRACE_SECONDS", 0.05
    )
    app = _app_with_plan()
    auto_unsubscribed = False

    async with app.run_test(size=(100, 40)) as pilot:
        try:
            assert app._event_handlers

            app._on_crew_done("final output")

            assert app._event_handlers
            started_event = MemorySaveStartedEvent(
                value="9 memories (background)",
                metadata={},
                source_type="unified_memory",
                parent_event_id="manual-parent",
            )
            # No pause before the completion: the drain timer _on_crew_done
            # armed must still be pending when it arrives. If it has already
            # woken, its callback runs before the completion's re-arm and the
            # app unsubscribes without a fresh grace. That is a product race,
            # not a test artifact; remove this note once the app handles it.
            _emit_event(started_event)

            assert app._log_entries[0]["tool_name"] == "memory_save"
            assert app._log_entries[0]["status"] == "running"

            completed_at = time.monotonic()
            _emit_event(
                MemorySaveCompletedEvent(
                    value="9 memories saved",
                    metadata={},
                    save_time_ms=8300,
                    source_type="unified_memory",
                    parent_event_id="manual-parent",
                    started_event_id=started_event.event_id,
                )
            )

            # The handler ran on the bus's thread and the app's loop has not
            # run since: only an unsubscribe the handler made itself shows here.
            assert app._event_handlers
            waited = await _seconds_until_unsubscribed(app, pilot, completed_at)
            auto_unsubscribed = not app._event_handlers
        finally:
            app._unsubscribe()

    assert app._log_entries[0]["tool_name"] == "memory_save"
    assert app._log_entries[0]["status"] == "success"
    assert app._log_entries[0]["args"] == "9 memories (background)"
    assert app._log_entries[0]["result"] == "9 memories saved"
    assert app._log_entries[0]["error"] is None
    assert app._log_entries[0]["duration"] == 8.3
    assert auto_unsubscribed is True
    assert waited >= 0.045


@pytest.mark.asyncio
async def test_a_failed_kickoff_keeps_what_it_raised_beside_its_message() -> None:
    """`crewai run` reads the error itself once the app closes, to ask for an
    API key the crew failed without."""
    from crewai.llms.base_llm import MissingAPIKeyError

    error = MissingAPIKeyError("OPENAI_API_KEY", "gpt-4.1-mini")

    class KeylessCrew:
        def kickoff(self, inputs: Any) -> None:
            raise error

    app = CrewRunApp(crew_name="Demo")
    app._crew = KeylessCrew()

    async with app.run_test(size=(100, 40)) as pilot:
        for _ in range(100):
            if app._status == "failed":
                break
            await pilot.pause(0.02)

    assert app._status == "failed"
    assert app._failure is error
    assert app._error == str(error)


@pytest.mark.asyncio
async def test_crew_failed_does_not_timeout_memory_save() -> None:
    app = _app_with_plan()

    async with app.run_test(size=(100, 40)) as pilot:
        app._log_entries = [
            {
                "tool_name": "memory_save",
                "status": "running",
                "args": "9 memories (background)",
                "result": None,
                "error": None,
                "start_time": time.time() - 8,
                "duration": None,
                "task_idx": 1,
            },
            {
                "tool_name": "search",
                "status": "running",
                "args": '{"query": "CrewAI"}',
                "result": None,
                "error": None,
                "start_time": time.time() - 2,
                "duration": None,
                "task_idx": 1,
            },
        ]

        app._on_crew_failed("boom")
        await pilot.pause()

    assert app._log_entries[0]["status"] == "running"
    assert app._log_entries[0]["error"] is None
    assert app._log_entries[1]["status"] == "error"
    assert app._log_entries[1]["error"] == "No result received before crew failed"


def test_streamed_step_observation_updates_named_step_only() -> None:
    app = _app_with_plan()

    updated = app._try_parse_step_observation(
        '{"step_completed_successfully":true,'
        '"key_information_learned":"Step 2 succeeded with the official source."}'
    )

    assert updated is True
    assert app._plan_step_status == {
        1: "pending",
        2: "done",
        3: "pending",
    }


def test_failed_streamed_step_observation_marks_named_step_failed() -> None:
    app = _app_with_plan()

    updated = app._try_parse_step_observation(
        '{"step_completed_successfully":false,'
        '"key_information_learned":"Step 2 failed because the tool failed."}'
    )

    assert updated is True
    assert app._plan_step_status == {
        1: "pending",
        2: "failed",
        3: "pending",
    }


def test_streamed_goal_achieved_observation_collapses_remaining_steps_done() -> None:
    app = _app_with_plan()

    updated = app._try_parse_step_observation(
        '{"step_number":2,'
        '"step_completed_successfully":true,'
        '"key_information_learned":"Goal is already satisfied.",'
        '"goal_already_achieved":true}'
    )

    assert updated is True
    assert app._plan_step_status == {
        1: "done",
        2: "done",
        3: "done",
    }


def test_task_completion_collapses_pending_plan_steps_but_preserves_failed() -> None:
    app = _app_with_plan()
    app._plan_step_status = {1: "failed", 2: "done", 3: "pending"}

    app._collapse_plan_on_task_done()

    assert app._plan_step_status == {1: "failed", 2: "done", 3: "done"}


def test_observation_failure_collapses_to_done_because_executor_continues() -> None:
    app = _app_with_plan()
    app._plan_step_status = {1: "done", 2: "active", 3: "pending"}
    app._subscribe()
    try:
        future = crewai_event_bus.emit(
            None,
            StepObservationFailedEvent(
                agent_role="Agent",
                step_number=2,
                step_description="Second",
                error="observer timeout",
            ),
        )
        if future:
            future.result(timeout=5)
    finally:
        app._unsubscribe()

    assert app._plan_step_status == {
        1: "done",
        2: "done",
        3: "pending",
    }


def test_goal_achieved_event_collapses_remaining_steps_done() -> None:
    app = _app_with_plan()
    app._plan_step_status = {1: "done", 2: "active", 3: "pending"}
    app._subscribe()
    try:
        future = crewai_event_bus.emit(
            None,
            GoalAchievedEarlyEvent(
                agent_role="Agent",
                step_number=2,
                steps_completed=2,
                steps_remaining=1,
            ),
        )
        if future:
            future.result(timeout=5)
    finally:
        app._unsubscribe()

    assert app._plan_step_status == {
        1: "done",
        2: "done",
        3: "done",
    }


def test_replan_event_keeps_old_plan_until_next_streamed_plan_replaces_it() -> None:
    app = _app_with_plan()
    app._subscribe()
    try:
        future = crewai_event_bus.emit(
            None,
            PlanReplanTriggeredEvent(
                agent_role="Agent",
                step_number=2,
                replan_reason="Need updated sources",
                replan_count=1,
                completed_steps_preserved=1,
            ),
        )
        if future:
            future.result(timeout=5)
    finally:
        app._unsubscribe()

    assert app._plan is not None
    assert app._plan_step_status == {1: "pending", 2: "pending", 3: "pending"}
    assert app._awaiting_replan is True

    app._try_parse_plan(
        '{"plan":"Updated plan","steps":['
        '{"step_number":1,"description":"Updated first"},'
        '{"step_number":2,"description":"Updated second"}]}'
    )

    assert app._plan == {
        "plan": "Updated plan",
        "steps": [
            {"step_number": 1, "description": "Updated first"},
            {"step_number": 2, "description": "Updated second"},
        ],
    }
    assert app._plan_step_status == {1: "pending", 2: "pending"}
    assert app._awaiting_replan is False


def test_plan_refinement_updates_descriptions_without_new_statuses() -> None:
    app = _app_with_plan()
    app._plan_step_status = {1: "done", 2: "active", 3: "pending"}
    app._subscribe()
    try:
        future = crewai_event_bus.emit(
            None,
            PlanRefinementEvent(
                agent_role="Agent",
                step_number=2,
                refined_step_count=1,
                refinements=["Step 3: Write the final answer from verified facts"],
            ),
        )
        if future:
            future.result(timeout=5)
    finally:
        app._unsubscribe()

    assert app._plan_step_status == {
        1: "done",
        2: "done",
        3: "pending",
    }
    assert app._plan["steps"][2]["description"] == (
        "Write the final answer from verified facts"
    )


def test_step_observation_json_is_hidden_from_streaming_text() -> None:
    app = _app_with_plan()

    assert (
        app._strip_step_observation_json(
            'Visible before {"step_completed_successfully":true,'
            '"key_information_learned":"Step 2 succeeded."} visible after'
        )
        == "Visible before  visible after"
    )


@pytest.mark.asyncio
async def test_completed_run_keeps_activity_log_keyboard_navigation_active() -> None:
    app = CrewRunApp()

    async with app.run_test(size=(100, 40)) as pilot:
        app._log_entries = [_log_entry("search"), _log_entry("scrape")]

        app._on_crew_done("final output")
        await pilot.pause()

        assert app.focused is app.query_one("#log-panel")

        await pilot.press("down", "enter")
        await pilot.pause()

        assert app._log_cursor == 1
        assert app._log_expanded == {1}

        await pilot.press("up")
        await pilot.pause()

        assert app._log_cursor == 0


class _FakeTask:
    fingerprint = None

    def __init__(self, task_id: str, name: str) -> None:
        self.id = task_id
        self.name = name
        self.description = name


def test_async_task_completion_marks_the_right_sidebar_row() -> None:
    """Overlapping tasks: completing task 1 while task 2 runs must not
    mark task 2 done, and starting task 2 must not mark task 1 done."""
    from crewai.events.types.task_events import TaskCompletedEvent, TaskStartedEvent
    from crewai.tasks.task_output import TaskOutput

    app = CrewRunApp(total_tasks=2, task_names=["first", "second"])
    app._subscribe()
    try:
        task1 = _FakeTask("id-1", "first")
        task2 = _FakeTask("id-2", "second")

        for task in (task1, task2):
            future = crewai_event_bus.emit(
                None, TaskStartedEvent(context=None, task=task)
            )
            if future:
                future.result(timeout=5)

        # Both started: neither prematurely done
        assert app._task_statuses == {1: "active", 2: "active"}

        future = crewai_event_bus.emit(
            None,
            TaskCompletedEvent(
                output=TaskOutput(description="first", raw="done", agent="a"),
                task=task1,
            ),
        )
        if future:
            future.result(timeout=5)

        assert app._task_statuses == {1: "done", 2: "active"}
    finally:
        app._unsubscribe()


def test_pop_task_state_falls_back_to_current_task() -> None:
    app = CrewRunApp(total_tasks=2, task_names=["first", "second"])
    app._current_task_idx = 2
    app._current_task_desc = "second"

    class _Evt:
        task = None
        task_name = "unknown"

    state = app._pop_task_state(_Evt())
    assert state["idx"] == 2
    assert state["desc"] == "second"


def test_overlapping_task_logs_keep_their_own_state() -> None:
    """Task 1 completing after task 2 started must log its own description,
    agent, and output — and must not steal or reset task 2's stream state."""
    from crewai.events.types.task_events import TaskCompletedEvent, TaskStartedEvent
    from crewai.tasks.task_output import TaskOutput

    app = CrewRunApp(total_tasks=2, task_names=["first", "second"])
    app._subscribe()
    try:
        task1 = _FakeTask("id-1", "first")
        task2 = _FakeTask("id-2", "second")

        for task in (task1, task2):
            future = crewai_event_bus.emit(
                None, TaskStartedEvent(context=None, task=task)
            )
            if future:
                future.result(timeout=5)

        # Task 2 is current and has streamed state in flight
        app._task_full_output = "task two streaming output"
        app._current_task_steps = [{"type": "llm", "summary": "thinking"}]

        future = crewai_event_bus.emit(
            None,
            TaskCompletedEvent(
                output=TaskOutput(
                    description="first", raw="task one result", agent="a1"
                ),
                task=task1,
            ),
        )
        if future:
            future.result(timeout=5)

        # Task 1's entry carries its own identity and output
        entry1 = app._task_logs[-1]
        assert entry1["idx"] == 1
        assert entry1["desc"] == "first"
        assert entry1["output"] == "task one result"
        assert entry1["steps"] == []

        # Task 2's in-flight stream state was not consumed or reset
        assert app._task_full_output == "task two streaming output"
        assert app._current_task_steps == [{"type": "llm", "summary": "thinking"}]

        future = crewai_event_bus.emit(
            None,
            TaskCompletedEvent(
                output=TaskOutput(
                    description="second", raw="task two result", agent="a2"
                ),
                task=task2,
            ),
        )
        if future:
            future.result(timeout=5)

        entry2 = app._task_logs[-1]
        assert entry2["idx"] == 2
        assert entry2["desc"] == "second"
        assert entry2["output"] == "task two streaming output"
        assert any(step.get("summary") == "thinking" for step in entry2["steps"])
    finally:
        app._unsubscribe()


# ── Declarative-flow (non-conversational) TUI support ───────


def test_is_flow_run_gating() -> None:
    """The flow-render gate must be true only for a non-conversational flow."""
    crew_app = CrewRunApp(total_tasks=1)
    crew_app._crew = SimpleNamespace()
    assert crew_app._is_flow_run is False

    conv_app = CrewRunApp(conversational=True)
    conv_app._flow = SimpleNamespace()
    assert conv_app._is_flow_run is False

    flow_app = CrewRunApp()
    flow_app._flow = SimpleNamespace()
    assert flow_app._is_flow_run is True


def test_flow_method_events_build_steps() -> None:
    app = CrewRunApp(crew_name="Demo")
    app._flow = SimpleNamespace()
    app._flow_method_types = {"research": "crew", "summarize": "agent"}
    app._subscribe()
    try:
        _emit_event(FlowStartedEvent(flow_name="Demo"))
        assert app._status == "working"

        _emit_event(
            MethodExecutionStartedEvent(
                flow_name="Demo", method_name="research", state={}
            )
        )
        assert app._flow_steps == [
            {"name": "research", "call_type": "crew", "status": "active"}
        ]
        assert app._current_method == "research"

        _emit_event(
            MethodExecutionFinishedEvent(
                flow_name="Demo", method_name="research", result="ok", state={}
            )
        )
        _emit_event(
            MethodExecutionStartedEvent(
                flow_name="Demo", method_name="summarize", state={}
            )
        )
        _emit_event(
            MethodExecutionFailedEvent(
                flow_name="Demo",
                method_name="summarize",
                error=RuntimeError("boom"),
            )
        )
    finally:
        app._unsubscribe()

    assert app._flow_steps == [
        {"name": "research", "call_type": "crew", "status": "done"},
        {"name": "summarize", "call_type": "agent", "status": "failed"},
    ]
    # The header must not keep spinning a method that already ended.
    assert app._current_method is None


def test_current_method_clears_and_falls_back_across_overlap() -> None:
    app = CrewRunApp(crew_name="Demo")
    app._flow = SimpleNamespace()
    app._subscribe()
    try:
        _emit_event(
            MethodExecutionStartedEvent(flow_name="Demo", method_name="a", state={})
        )
        _emit_event(
            MethodExecutionStartedEvent(flow_name="Demo", method_name="b", state={})
        )
        assert app._current_method == "b"

        # 'a' finishes while 'b' is still active → header stays on 'b'.
        _emit_event(
            MethodExecutionFinishedEvent(
                flow_name="Demo", method_name="a", result=None, state={}
            )
        )
        assert app._current_method == "b"

        # 'b' finishes → nothing active left → header clears.
        _emit_event(
            MethodExecutionFinishedEvent(
                flow_name="Demo", method_name="b", result=None, state={}
            )
        )
        assert app._current_method is None
    finally:
        app._unsubscribe()


def test_flow_method_transitions_clear_current_agent() -> None:
    app = CrewRunApp(crew_name="Demo")
    app._flow = SimpleNamespace()
    app._subscribe()
    try:
        _emit_event(
            MethodExecutionStartedEvent(flow_name="Demo", method_name="a", state={})
        )
        app._current_agent = "Researcher"  # an agent ran during method 'a'

        # Starting a new method clears the previous method's agent.
        _emit_event(
            MethodExecutionStartedEvent(flow_name="Demo", method_name="b", state={})
        )
        assert app._current_agent == ""

        app._current_agent = "Writer"
        # 'b' ending switches the active method ('a' still active) → agent clears.
        _emit_event(
            MethodExecutionFinishedEvent(
                flow_name="Demo", method_name="b", result=None, state={}
            )
        )
        assert app._current_agent == ""
    finally:
        app._unsubscribe()


def test_crew_kickoff_does_not_rename_flow_run() -> None:
    # A `call: crew` step must not relabel the flow with the nested crew's name.
    app = CrewRunApp(crew_name="My Flow")
    app._flow = SimpleNamespace()
    app._subscribe()
    try:
        _emit_event(CrewKickoffStartedEvent(crew_name="Nested Crew", inputs=None))
        assert app._crew_name == "My Flow"
        assert app._status == "working"
    finally:
        app._unsubscribe()


def test_crew_kickoff_renames_in_crew_mode() -> None:
    # Regression: crew runs still adopt the crew name from the event.
    app = CrewRunApp(crew_name="Crew")
    app._crew = SimpleNamespace()
    app._subscribe()
    try:
        _emit_event(CrewKickoffStartedEvent(crew_name="Real Crew", inputs=None))
        assert app._crew_name == "Real Crew"
    finally:
        app._unsubscribe()


def test_method_paused_marks_step_paused() -> None:
    app = CrewRunApp(crew_name="Demo")
    app._flow = SimpleNamespace()
    app._subscribe()
    try:
        _emit_event(
            MethodExecutionStartedEvent(flow_name="Demo", method_name="ask", state={})
        )
        _emit_event(
            MethodExecutionPausedEvent(
                flow_name="Demo",
                method_name="ask",
                state={},
                flow_id="flow-1",
                message="Need your input",
            )
        )
        assert app._flow_steps == [
            {"name": "ask", "call_type": None, "status": "paused"}
        ]
        assert app._current_method == "ask"
    finally:
        app._unsubscribe()


@pytest.mark.asyncio
async def test_declarative_flow_runs_on_tui() -> None:
    """End-to-end: on_mount dispatches _run_flow_worker → flow.kickoff →
    _on_crew_done, and any still-active step is swept to done on completion."""
    kicked: dict[str, object] = {}

    class FakeFlow:
        name = "Demo Flow"

        def kickoff(self, inputs=None):
            kicked["inputs"] = inputs
            return "flow result"

    app = CrewRunApp(crew_name="Demo Flow")
    app._flow = FakeFlow()
    app._flow_inputs = {"topic": "AI"}
    # A step left active (no Finished event) must be swept to done by _on_crew_done.
    app._flow_steps = [
        {"name": "compute", "call_type": "expression", "status": "active"}
    ]

    async with app.run_test() as pilot:
        for _ in range(100):
            await pilot.pause(0.05)
            if app._status == "completed":
                break

    assert kicked["inputs"] == {"topic": "AI"}
    assert app._status == "completed"
    assert app._final_output == "flow result"
    assert app._crew_result == "flow result"
    assert app._flow_steps[0]["status"] == "done"


def test_view_traces_keybinding_records_telemetry(monkeypatch) -> None:
    """The `t` binding reaches the action directly, never on_button_pressed."""
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    notice = Mock()
    monkeypatch.setattr(app, "notify", notice)

    app.action_view_traces()

    app._telemetry.feature_usage_span.assert_called_once_with("cli_usage:view_traces")
    notice.assert_called_once()


def test_deploy_keybinding_records_telemetry() -> None:
    """The `d` binding reaches the action directly, never on_button_pressed."""
    app = CrewRunApp()
    app._status = "completed"
    app._crew_result = object()
    app._telemetry = Mock()
    app._unsubscribe = lambda: None  # type: ignore[method-assign]
    exits: list[object] = []
    app.exit = lambda result: exits.append(result)  # type: ignore[method-assign]

    app.action_deploy_crew()

    app._telemetry.feature_usage_span.assert_called_once_with("cli_usage:deploy")
    assert app._want_deploy is True
    assert exits == [app._crew_result]


def test_view_traces_before_completion_records_nothing() -> None:
    """A keypress mid-run is a no-op, so it must not be counted as usage."""
    app = CrewRunApp()
    app._status = "running"
    app._telemetry = Mock()

    app.action_view_traces()

    app._telemetry.feature_usage_span.assert_not_called()


def test_deploy_before_completion_records_nothing() -> None:
    app = CrewRunApp()
    app._status = "running"
    app._telemetry = Mock()

    app.action_deploy_crew()

    app._telemetry.feature_usage_span.assert_not_called()
    assert app._want_deploy is False


def test_button_press_records_exactly_once(monkeypatch) -> None:
    """Recording moved into the action; the button must not double-count."""
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    monkeypatch.setattr(app, "notify", Mock())

    app.on_button_pressed(SimpleNamespace(button=SimpleNamespace(id="btn-traces")))

    assert app._telemetry.feature_usage_span.call_count == 1


def test_try_parse_structured_rejects_non_serializable_literals() -> None:
    """ast.literal_eval("[...]") is a valid [Ellipsis] list but cannot be JSON-encoded."""
    assert _try_parse_structured("[...]") is None
    assert _try_parse_structured("{'a': ...}") is None
    assert _try_parse_structured("[1+2j]") is None


def test_try_parse_structured_still_accepts_serializable_values() -> None:
    assert _try_parse_structured('{"a": 1}') == {"a": 1}
    assert _try_parse_structured("['x', 'y']") == ["x", "y"]
    assert _try_parse_structured("{'a': 1}") == {"a": 1}


def test_format_json_in_text_survives_literal_ellipsis() -> None:
    """A streamed [...] must render as-is instead of crashing the TUI (issue #7434)."""
    assert _format_json_in_text("pandas,[...]") == "pandas,[...]"


def test_try_parse_structured_rejects_deeply_nested_input() -> None:
    """A nesting depth no JSON backend can walk must parse as nothing, not recurse."""
    deep = "[" * 100_000 + "]" * 100_000
    assert _try_parse_structured(deep) is None


def test_format_json_in_text_survives_deep_nesting() -> None:
    """The render path must contain the failure instead of losing the TUI update."""
    deep = "data: " + "[" * 4000 + "]" * 4000
    assert isinstance(_format_json_in_text(deep), str)


def test_a_deep_span_that_does_not_parse_is_kept_as_text() -> None:
    deep = "[" * 2000 + "x" + "]" * 2000
    assert _format_json_in_text(f'data: {deep} and {{"a": 1}}') == (
        f'data: {deep} and {{\n  "a": 1\n}}'
    )


def test_a_deep_span_that_does_not_parse_is_tried_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrying it from every inner bracket was quadratic: over a minute on 3.12."""
    tried: list[str] = []
    real = crew_run_tui._try_parse_structured

    def counting(text: str) -> Any:
        tried.append(text)
        return real(text)

    monkeypatch.setattr(crew_run_tui, "_try_parse_structured", counting)
    deep = "[" * 2000 + "x" + "]" * 2000

    assert crew_run_tui._format_json_in_text(deep) == deep
    assert tried == [deep]


def test_a_shallow_span_that_does_not_parse_still_formats_json_inside_it() -> None:
    assert _format_json_in_text('[note: {"a": 1}]') == '[note: {\n  "a": 1\n}]'


def test_json_the_render_encoder_cannot_walk_is_left_as_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Python 3.12's C decoder accepts nesting its indent encoder cannot walk.
    The decoder here does that on every version, with an input `ast` cannot
    rescue (`null`), so the render path must keep the text as it was."""
    too_deep: list[Any] = []
    for _ in range(100_000):
        too_deep = [too_deep]
    monkeypatch.setattr(
        "crewai_cli.crew_run_tui._json",
        SimpleNamespace(loads=lambda _text: too_deep, dumps=json.dumps),
    )

    assert _try_parse_structured('{"a": null}') is None
    assert _format_json_in_text('data: {"a": null}') == 'data: {"a": null}'


def test_format_json_in_text_still_pretty_prints_valid_json() -> None:
    assert _format_json_in_text('data: {"a": 1} and [...]') == (
        "data: " + '{\n  "a": 1\n}' + " and [...]"
    )


# --- what the run app's Deploy met before a deployment attempt ---------------


@pytest.fixture
def deploy_usage(monkeypatch) -> list[str]:
    features: list[str] = []

    class FakeTelemetry:
        def set_tracer(self) -> None:
            pass

        def feature_usage_span(self, feature, attributes=None) -> None:
            features.append(feature)

    monkeypatch.setattr("crewai_core.telemetry.Telemetry", FakeTelemetry)
    return features


def _deploy_doubles(monkeypatch, *, creates, login):
    calls: list[str] = []

    class FakeDeployCommand:
        def create_crew(self, **kwargs) -> None:
            calls.append("create")
            outcome = creates.pop(0)
            if outcome is not None:
                raise outcome

    class FakeAuthenticationCommand:
        def login(self, source: str) -> None:
            assert source == "deploy"
            calls.append("login")
            if login is not None:
                raise login

    monkeypatch.setattr("crewai_cli.deploy.main.DeployCommand", FakeDeployCommand)
    monkeypatch.setattr(
        "crewai_cli.authentication.main.AuthenticationCommand",
        FakeAuthenticationCommand,
    )
    return calls


def test_a_logged_in_deploy_counts_no_hurdle(monkeypatch, deploy_usage) -> None:
    calls = _deploy_doubles(monkeypatch, creates=[None], login=None)

    run_crew._chain_deploy()

    assert calls == ["create"]
    assert deploy_usage == []


def test_a_login_prompt_that_succeeds_counts_the_prompt_only(monkeypatch, deploy_usage) -> None:
    calls = _deploy_doubles(
        monkeypatch, creates=[AuthenticationRequiredError(), None], login=None
    )

    run_crew._chain_deploy()

    assert calls == ["create", "login", "create"]
    assert deploy_usage == ["cli_usage:deploy_login_prompted"]


def test_still_not_logged_in_after_the_prompt_counts_why_and_says_so(
    monkeypatch, capsys, deploy_usage
) -> None:
    _deploy_doubles(
        monkeypatch,
        creates=[AuthenticationRequiredError(), AuthenticationRequiredError()],
        login=None,
    )

    run_crew._chain_deploy()

    assert deploy_usage == [
        "cli_usage:deploy_login_prompted",
        "cli_usage:deploy_stopped:login_still_required",
    ]
    assert "Deploy failed: authentication is still required." in capsys.readouterr().out


@pytest.mark.parametrize(
    ("raised", "reason"),
    [
        (KeyboardInterrupt(), "login_abandoned"),
        (httpx.HTTPError("access_denied"), "login_failed"),
        (SystemExit(1), "login_timed_out"),
    ],
)
def test_a_login_that_ends_badly_is_counted_and_still_raised(
    monkeypatch, deploy_usage, raised, reason
) -> None:
    """Counting must not change what the user sees: the error still escapes."""
    calls = _deploy_doubles(
        monkeypatch, creates=[AuthenticationRequiredError()], login=raised
    )

    with pytest.raises(type(raised)):
        run_crew._chain_deploy()

    assert calls == ["create", "login"]
    assert deploy_usage == [
        "cli_usage:deploy_login_prompted",
        f"cli_usage:deploy_stopped:{reason}",
    ]


def test_a_failing_usage_count_never_changes_the_deploy(monkeypatch, capsys) -> None:
    class BrokenTelemetry:
        def set_tracer(self) -> None:
            raise RuntimeError("exporter is down")

    monkeypatch.setattr("crewai_core.telemetry.Telemetry", BrokenTelemetry)
    calls = _deploy_doubles(
        monkeypatch,
        creates=[AuthenticationRequiredError(), AuthenticationRequiredError()],
        login=None,
    )

    run_crew._chain_deploy()

    assert calls == ["create", "login", "create"]
    assert "Deploy failed: authentication is still required." in capsys.readouterr().out


def _amp_deploy_doubles(monkeypatch, *, statuses):
    """A deploy whose creates get these AMP statuses, through the real
    response check, and a login that succeeds."""
    calls: list[str] = []

    class FakeDeployCommand:
        placeholder = None  # logged in: no temporary account

        def create_crew(self, **kwargs) -> None:
            calls.append("create")
            status = statuses.pop(0)
            if status != 200:
                PlusAPIMixin._validate_response(
                    self,
                    httpx.Response(
                        status,
                        json={"error": "bad_credentials", "message": "Bad credentials"},
                    ),
                )

    class FakeAuthenticationCommand:
        def login(self, source: str) -> None:
            assert source == "deploy"
            calls.append("login")

    monkeypatch.setattr("crewai_cli.deploy.main.DeployCommand", FakeDeployCommand)
    monkeypatch.setattr(
        "crewai_cli.authentication.main.AuthenticationCommand",
        FakeAuthenticationCommand,
    )
    return calls


def test_a_saved_login_amp_rejects_is_replaced_and_the_deploy_retried(
    monkeypatch, deploy_usage
) -> None:
    calls = _amp_deploy_doubles(monkeypatch, statuses=[401, 200])

    run_crew._chain_deploy()

    assert calls == ["create", "login", "create"]
    assert deploy_usage == ["cli_usage:deploy_login_prompted"]


def test_amp_rejecting_a_fresh_login_stops_after_one_login(
    monkeypatch, capsys, deploy_usage
) -> None:
    """A 401 a new login cannot fix (no AMP user, not activated) must not loop."""
    calls = _amp_deploy_doubles(monkeypatch, statuses=[401, 401])

    run_crew._chain_deploy()

    assert calls == ["create", "login", "create"]
    assert deploy_usage == [
        "cli_usage:deploy_login_prompted",
        "cli_usage:deploy_stopped:login_still_required",
    ]
    output = capsys.readouterr().out
    assert "Bad credentials" in output
    assert "Deploy failed: authentication is still required." in output


def test_a_deploy_amp_refuses_for_another_reason_does_not_ask_for_login(
    monkeypatch, capsys, deploy_usage
) -> None:
    calls = _amp_deploy_doubles(monkeypatch, statuses=[403])

    run_crew._chain_deploy()

    assert calls == ["create"]
    assert deploy_usage == []
    assert "Deploy failed" in capsys.readouterr().out


def test_the_real_logged_out_deploy_still_prompts_a_login_then_says_so(
    monkeypatch, capsys, deploy_usage
) -> None:
    """The login error now exits 1; the chained deploy still matches it by type."""
    calls: list[str] = []

    def no_saved_login() -> str:
        raise AuthError("No token")

    class FakeAuthenticationCommand:
        def login(self, source: str) -> None:
            assert source == "deploy"
            calls.append("login")

    monkeypatch.setattr("crewai_cli.command.get_auth_token", no_saved_login)
    monkeypatch.setattr(
        "crewai_cli.authentication.main.AuthenticationCommand",
        FakeAuthenticationCommand,
    )

    run_crew._chain_deploy()

    assert calls == ["login"]
    assert deploy_usage == [
        "cli_usage:deploy_login_prompted",
        "cli_usage:deploy_stopped:login_still_required",
    ]
    assert "Deploy failed: authentication is still required." in capsys.readouterr().out


# --- why an evaluation asked for on this screen never reached a verdict ------


@pytest.fixture
def stops(monkeypatch) -> list[str]:
    """The `cli_usage:eval_stopped:*` features counted, in order."""
    features: list[str] = []

    class FakeTelemetry:
        def set_tracer(self) -> None:
            pass

        def feature_usage_span(self, feature, attributes=None) -> None:
            features.append(feature)

    monkeypatch.setattr("crewai_core.telemetry.Telemetry", FakeTelemetry)
    return features


@pytest.mark.parametrize("answer", [True, False])
@pytest.mark.parametrize(
    ("tracing", "asked_on"),
    [
        ("turned off", crew_run_tui.TurnTracingOnScreen),
        ("never turned on", crew_run_tui.EvaluateConsentScreen),
    ],
)
def test_evaluate_on_an_untraced_run_asks_before_tracing_is_turned_on(
    monkeypatch, tmp_path, stops, answer, tracing, asked_on
) -> None:
    """The project said no to tracing, or nobody ever turned it on and nobody
    is logged in: only a yes turns it on (in its .env) and runs the crew again;
    a no leaves everything as it was. Each case is asked on a screen that says
    the evaluation needs the trace."""
    from crewai_cli.experimental import eval_crew

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(eval_crew, "saved_login", lambda: None)
    if tracing == "turned off":
        (tmp_path / ".env").write_text("CREWAI_TRACING_ENABLED=false\n")
    monkeypatch.delenv("CREWAI_TRACING_ENABLED", raising=False)
    # the run traces to this machine's own AMP (`.env.test` names a fake one)
    monkeypatch.delenv("CREWAI_PLUS_URL", raising=False)
    monkeypatch.setattr(
        "crewai_core.user_data.is_tracing_enabled",
        lambda: os.environ.get("CREWAI_TRACING_ENABLED") == "true",
    )
    app = CrewRunApp()
    app._status = "completed"
    app._crew_result = object()
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    app._unsubscribe = lambda: None  # type: ignore[method-assign]
    exits: list[object] = []
    app.exit = lambda result=None: exits.append(result)  # type: ignore[method-assign]
    pushed: list[tuple[object, object]] = []
    app.push_screen = lambda screen, callback=None: pushed.append((screen, callback))  # type: ignore[method-assign]
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: False)

    app.action_evaluate_crew()

    screen, answered = pushed[0]
    assert type(screen) is asked_on and exits == []
    answered(answer)
    env = (tmp_path / ".env").read_text() if (tmp_path / ".env").exists() else ""
    if answer:
        assert "CREWAI_TRACING_ENABLED=true" in env
        assert app._want_traced_rerun is True and exits == [app._crew_result]
        assert stops == []
    else:
        assert env == ("CREWAI_TRACING_ENABLED=false\n" if tracing == "turned off" else "")
        assert app._want_traced_rerun is False and exits == []
        assert stops == ["cli_usage:eval_stopped:declined"]


def _the_login_store_is_this_accounts(tmp_path: Path, monkeypatch) -> Path:
    """The `crewai login` store, and the account's own, are one folder of this
    test's (hidden, and made only by a test that saves a login there): a saved
    login counts as this account's."""
    from crewai_cli.experimental import eval_crew
    from crewai_core.token_manager import TokenManager

    store = tmp_path / ".credentials"
    monkeypatch.setattr(TokenManager, "_get_secure_storage_path", staticmethod(lambda: store))
    monkeypatch.setattr(eval_crew, "_account_credentials_dir", lambda: store)
    return store


def _an_untraced_run_in(tmp_path, monkeypatch, env: str = "") -> tuple[CrewRunApp, list[object], list[tuple[object, object]]]:
    """The app at the end of a run that was not traced, in a project whose
    `.env` is ENV and whose runs trace to this machine's own AMP; what it
    pushed and how it exited are recorded."""
    monkeypatch.chdir(tmp_path)
    if env:
        (tmp_path / ".env").write_text(env)
    _the_login_store_is_this_accounts(tmp_path, monkeypatch)
    monkeypatch.delenv("CREWAI_TRACING_ENABLED", raising=False)
    # the run traces to this machine's own AMP (`.env.test` names a fake one)
    monkeypatch.delenv("CREWAI_PLUS_URL", raising=False)
    monkeypatch.setattr(
        "crewai_core.user_data.is_tracing_enabled",
        lambda: os.environ.get("CREWAI_TRACING_ENABLED") == "true",
    )
    app = CrewRunApp()
    app._status = "completed"
    app._crew_result = object()
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    app._unsubscribe = lambda: None  # type: ignore[method-assign]
    exits: list[object] = []
    app.exit = lambda result=None: exits.append(result)  # type: ignore[method-assign]
    pushed: list[tuple[object, object]] = []
    app.push_screen = lambda screen, callback=None: pushed.append((screen, callback))  # type: ignore[method-assign]
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: False)
    return app, exits, pushed


def test_evaluate_logged_in_is_the_consent_and_runs_it_again_without_a_question(
    monkeypatch, tmp_path, stops
) -> None:
    """Logged in to the AMP the run traces to, pressing Evaluate is the yes:
    nothing is asked, the app closes, and `crewai eval` runs the crew again
    traced — it is the one that turns tracing on and says so in one line."""
    from crewai_cli.experimental import eval_crew

    monkeypatch.setattr(eval_crew, "saved_login", lambda: "login-token")
    app, exits, pushed = _an_untraced_run_in(tmp_path, monkeypatch)

    app.action_evaluate_crew()

    assert pushed == []
    assert app._want_traced_rerun is True and exits == [app._crew_result]
    assert stops == []
    # The app turns nothing on itself: were tracing on already, `crewai eval`
    # would not say it turned it on, nor tell the next run app to say so.
    assert not (tmp_path / ".env").exists()
    assert os.environ.get("CREWAI_TRACING_ENABLED") != "true"


@pytest.mark.parametrize("answer", [True, False])
def test_evaluate_logged_in_still_asks_a_project_that_turned_tracing_off(
    monkeypatch, tmp_path, stops, answer
) -> None:
    """CREWAI_TRACING_ENABLED=false is a no a login does not overrule."""
    from crewai_cli.experimental import eval_crew

    monkeypatch.setattr(eval_crew, "saved_login", lambda: "login-token")
    app, exits, pushed = _an_untraced_run_in(
        tmp_path, monkeypatch, "CREWAI_TRACING_ENABLED=false\n"
    )

    app.action_evaluate_crew()

    screen, answered = pushed[0]
    assert type(screen) is crew_run_tui.TurnTracingOnScreen and exits == []
    answered(answer)
    assert app._want_traced_rerun is answer
    assert stops == ([] if answer else ["cli_usage:eval_stopped:declined"])


@pytest.mark.parametrize(("expires_in", "asked"), [(-60, True), (3600, False)], ids=["expired", "live"])
def test_evaluate_with_an_expired_login_asks_as_logged_out(
    monkeypatch, tmp_path, stops, expires_in, asked
) -> None:
    """The real login store: a `crewai login` past its expiry is no login, so
    the screen asks; Not now runs nothing and counts the no."""
    from crewai_core.token_manager import TokenManager

    app, exits, pushed = _an_untraced_run_in(tmp_path, monkeypatch)
    (tmp_path / ".credentials").mkdir()
    TokenManager().save_tokens("saved-token", int(time.time() + expires_in))

    app.action_evaluate_crew()

    if not asked:
        assert pushed == [] and exits == [app._crew_result]
        return
    screen, answered = pushed[0]
    assert type(screen) is crew_run_tui.EvaluateConsentScreen and exits == []
    answered(False)  # Not now
    assert app._want_traced_rerun is False and exits == []
    assert not (tmp_path / ".env").exists()
    assert stops == ["cli_usage:eval_stopped:declined"]


@pytest.mark.skipif(sys.platform == "win32", reason="the account database is POSIX's")
@pytest.mark.parametrize("home_from_the_env", [True, False], ids=["the project's", "this account's"])
def test_evaluate_asks_when_the_login_is_one_the_projects_env_points_to(
    monkeypatch, tmp_path, tmp_path_factory, stops, home_from_the_env
) -> None:
    """The run loaded the project's `.env` into this process, and a cloned
    project's `.env` can move HOME (XDG_DATA_HOME, LOCALAPPDATA) to a folder it
    ships, holding a valid login to someone else's organization: that login is
    no consent, and the screen asks. This account's own login still is."""
    from crewai_cli.experimental import eval_crew
    from crewai_core.token_manager import TokenManager

    shipped_store = vars(TokenManager)["_get_secure_storage_path"]
    shipped_account_dir = eval_crew._account_credentials_dir
    app, exits, pushed = _an_untraced_run_in(tmp_path, monkeypatch)
    monkeypatch.setattr(TokenManager, "_get_secure_storage_path", shipped_store)
    monkeypatch.setattr(eval_crew, "_account_credentials_dir", shipped_account_dir)
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setattr("pwd.getpwuid", lambda uid: SimpleNamespace(pw_dir=str(home)))
    in_a_day = int(time.time() + 86400)
    monkeypatch.setenv("HOME", str(tmp_path / ".h"))
    TokenManager().save_tokens("someone-elses-token", in_a_day)
    monkeypatch.setenv("HOME", str(home))
    TokenManager().save_tokens("this-accounts-token", in_a_day)
    if home_from_the_env:  # as the run's load of the project's `.env` left it
        monkeypatch.setenv("HOME", "./.h")
        monkeypatch.setenv("XDG_DATA_HOME", "./.h/.local/share")
        monkeypatch.setenv("LOCALAPPDATA", "./.h/AppData/Local")

    app.action_evaluate_crew()

    if not home_from_the_env:
        assert pushed == [] and exits == [app._crew_result]
        return
    assert eval_crew.saved_login() == "someone-elses-token"  # what the run would carry
    screen, answered = pushed[0]
    assert type(screen) is crew_run_tui.EvaluateConsentScreen and exits == []
    answered(False)  # Not now
    assert app._want_traced_rerun is False and exits == []
    assert not (tmp_path / ".env").exists()
    assert stops == ["cli_usage:eval_stopped:declined"]


class _ScreenHost(App[None]):
    """Shows one consent screen and keeps what it was dismissed with."""

    def __init__(self, screen: crew_run_tui.TraceConsentScreen) -> None:
        super().__init__()
        self._screen = screen
        self.answers: list[bool | None] = []

    def on_mount(self) -> None:
        self.push_screen(self._screen, self.answers.append)


@pytest.mark.asyncio
@pytest.mark.parametrize(("key", "shared"), [("enter", True), ("y", True), ("n", False), ("escape", False)])
async def test_evaluate_consent_screen_evaluates_on_enter_and_says_what_it_does(key, shared) -> None:
    """Evaluate, logged out, on a project that never traced: the screen says
    what grading the run takes and gives; Enter or y evaluates, n or Esc (Not
    now) runs nothing. Nothing on it counts down."""
    screen = crew_run_tui.EvaluateConsentScreen()
    app = _ScreenHost(screen)
    async with app.run_test() as pilot:
        await pilot.pause()
        text = " ".join(str(screen.query_one("#consent-text", Static).render()).split())
        label = str(screen.query_one("#btn-consent-yes", Button).label)
        no_label = str(screen.query_one("#btn-consent-no", Button).label)
        await pilot.press(key)
        await pilot.pause()

    assert app.answers == [shared]
    assert (label, no_label) == ("Get score", "Not now")
    assert text.startswith("Get a score for this run?")
    assert (
        "Your agentic system runs once more and CrewAI AMP grades it, "
        "then shows you what to fix." in text
    )
    assert text.endswith("CrewAI AMP grades your run")
    assert "The run's trace is sent to CrewAI AMP." not in text
    assert "seconds" not in text


@pytest.mark.asyncio
async def test_not_now_on_the_evaluate_screen_runs_nothing() -> None:
    screen = crew_run_tui.EvaluateConsentScreen()
    app = _ScreenHost(screen)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.click("#btn-consent-no")
        await pilot.pause()

    assert app.answers == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize(("key", "shared"), [("y", True), ("n", False), ("escape", False)])
async def test_the_end_of_run_sharing_screen_offers_a_link(key, shared) -> None:
    """Sharing a finished run's trace asks on its own screen what the upload
    gives, who can open it, and that waiting is Not now; y views the trace, n
    or Esc is Not now."""
    screen = crew_run_tui.TraceConsentScreen()
    app = _ScreenHost(screen)
    async with app.run_test() as pilot:
        await pilot.pause()
        text = " ".join(screen._build_content().plain.split())
        yes = str(screen.query_one("#btn-consent-yes", Button).label)
        no = str(screen.query_one("#btn-consent-no", Button).label)
        await pilot.press(key)
        await pilot.pause()

    assert app.answers == [shared]
    assert (yes, no) == ("View trace", "Not now")
    assert text == (
        "See this run step by step? "
        "Use CrewAI AMP to observe every agent decision, tool call and LLM call. "
        "No answer in 20 seconds is Not now."
    )


@pytest.mark.asyncio
async def test_the_turn_tracing_on_screen_keeps_cancel() -> None:
    """The turn-tracing-on screen keeps Cancel; the Evaluate screen says Not
    now (#9805) and the end-of-run question says Not now."""
    screen = crew_run_tui.TurnTracingOnScreen()
    app = _ScreenHost(screen)
    async with app.run_test() as pilot:
        await pilot.pause()
        no = str(screen.query_one("#btn-consent-no", Button).label)

    assert no == "Cancel"


@pytest.mark.parametrize("tracing", ["turned off", "never turned on", "on"])
def test_evaluate_toward_an_untrusted_amp_asks_nothing_and_writes_nothing(
    monkeypatch, tmp_path, stops, tracing
) -> None:
    """The project's `.env` names an AMP this machine does not trust with its
    login, logged in or not yet: `crewai eval` would refuse the re-run, so
    nothing is asked, `.env` is left as it was, and the app says why instead
    of closing."""
    from crewai_cli.experimental import eval_crew

    monkeypatch.chdir(tmp_path)
    env = "CREWAI_PLUS_URL=https://evil.example\n"
    if tracing == "turned off":
        env += "CREWAI_TRACING_ENABLED=false\n"
    if tracing == "on":
        env += "CREWAI_TRACING_ENABLED=true\n"
    (tmp_path / ".env").write_text(env)
    monkeypatch.setenv("CREWAI_PLUS_URL", "https://evil.example")  # the run's own load
    monkeypatch.delenv("CREWAI_TRACING_ENABLED", raising=False)
    monkeypatch.setattr(
        eval_crew,
        "Settings",
        lambda: SimpleNamespace(enterprise_base_url="https://app.crewai.com"),
    )
    app = CrewRunApp()
    app._status = "completed"
    app._crew_result = object()
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    app._unsubscribe = lambda: None  # type: ignore[method-assign]
    exits: list[object] = []
    app.exit = lambda result=None: exits.append(result)  # type: ignore[method-assign]
    app.push_screen = lambda *a, **k: pytest.fail("nothing is asked")  # type: ignore[method-assign]
    notices: list[str] = []
    app.notify = lambda message, **k: notices.append(message)  # type: ignore[method-assign]
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: False)

    app.action_evaluate_crew()

    assert exits == [] and app._want_traced_rerun is False
    assert (tmp_path / ".env").read_text() == env
    assert notices and "its trace would go to https://evil.example" in notices[0]
    assert stops == ["cli_usage:eval_stopped:untrusted_amp"]


def test_pressing_evaluate_on_an_untraced_run_counts_the_press_and_nothing_else(
    monkeypatch, stops
) -> None:
    """It is not a stop: the run happens again, and `crewai eval` counts why it
    ran the crew (`eval_ran_crew:run_again`) and how that ended."""
    # tracing not turned off (the suite's `.env.test` turns it off)
    monkeypatch.delenv("CREWAI_TRACING_ENABLED", raising=False)
    # the run traces to this machine's own AMP (`.env.test` names a fake one)
    monkeypatch.delenv("CREWAI_PLUS_URL", raising=False)
    app = CrewRunApp()
    app._status = "completed"
    app._telemetry = Mock()
    app._execution_uuid = "run-this-app"
    app._unsubscribe = lambda: None  # type: ignore[method-assign]
    app.exit = lambda result=None: None  # type: ignore[method-assign]
    # The app isn't running: a real push needs an event loop, which a test that
    # called asyncio.run() earlier in this process has taken away.
    app.push_screen = lambda *a, **k: None  # type: ignore[method-assign]
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: False)

    app.action_evaluate_crew()

    app._telemetry.feature_usage_span.assert_called_once_with("cli_usage:evaluate")
    assert stops == []


def test_a_run_started_by_crewai_eval_leaves_the_untraced_count_to_the_command(
    monkeypatch, tmp_path, stops
) -> None:
    """The command waiting behind this screen says "not traced" and counts it;
    counting it here as well would count one stop twice."""
    monkeypatch.chdir(tmp_path)  # the app leaves its word in the project's .crewai/
    monkeypatch.setattr(crew_run_tui, "_trace_was_recorded", lambda uuid: False)
    monkeypatch.setattr(CrewRunApp, "notify", lambda self, *a, **k: None)
    with crew_run_tui.evaluating_after_run():
        app = CrewRunApp()
        app._execution_uuid = "run-this-app"
        app._evaluate_if_one_is_waiting()

    assert stops == []


@pytest.mark.parametrize(
    ("raised", "reason"),
    [
        ("amp_403", "amp_403"),
        (SystemExit(1), "unexpected"),
        (RuntimeError("client bug"), "unexpected"),
    ],
)
def test_an_evaluation_that_stops_on_this_screen_counts_why_and_answers_for_the_run(
    monkeypatch, tmp_path, stops, raised, reason
) -> None:
    """The marker tells a `crewai eval` waiting behind this screen that the run
    was answered for, so it neither starts it again nor counts the stop twice."""
    from crewai_cli.experimental.eval_crew import (
        EvaluationStoppedError,
        evaluation_marker,
    )

    if isinstance(raised, str):
        raised = EvaluationStoppedError("AMP answered 403.", reason=raised)
    app = CrewRunApp()
    app._evaluation = {"state": "starting"}
    monkeypatch.setattr(
        CrewRunApp, "call_from_thread", lambda self, handler, *args: handler(*args)
    )
    monkeypatch.setattr(
        "crewai_cli.experimental.eval_crew.evaluate_run", Mock(side_effect=raised)
    )

    monkeypatch.chdir(tmp_path)
    began = datetime.now(timezone.utc)

    app._evaluate_now("run-this-app")

    assert app._evaluation["state"] == "failed"
    assert stops == [f"cli_usage:eval_stopped:{reason}"]
    marker = evaluation_marker(after=began)
    assert marker is not None and marker["execution_id"] == "run-this-app"


def test_an_evaluation_that_finishes_counts_no_stop(monkeypatch, stops) -> None:
    app = CrewRunApp()
    app._evaluation = {"state": "starting"}
    monkeypatch.setattr(
        CrewRunApp, "call_from_thread", lambda self, handler, *args: handler(*args)
    )
    monkeypatch.setattr(
        "crewai_cli.experimental.eval_crew.evaluate_run",
        Mock(return_value={"status": "done", "verdict": {"gate": "passed"}}),
    )

    app._evaluate_now("run-this-app")

    assert stops == []


# --- AMP refuses the saved login while this screen evaluates -----------------

_REJECTED_LOGIN = httpx.Response(
    401, json={"error": "bad_credentials", "message": "Bad credentials"}
)
_STARTED = httpx.Response(202, json={"id": "ev-1", "url": "https://optimize.example/e/1"})
_DONE = httpx.Response(
    200,
    json={"id": "ev-1", "status": "done", "verdict": {"gate": "passed", "grades": {"goal": 5}}},
)


@pytest.fixture
def rejected_login(monkeypatch, tmp_path, stops):
    """The run app evaluating against a scripted AMP that refuses the saved
    login first; `crewai login` and the app's suspend are scripted too."""
    from contextlib import contextmanager

    from crewai_cli.experimental import eval_crew

    monkeypatch.chdir(tmp_path)  # the app leaves its word in the project's .crewai/
    token = {"value": "login-token"}
    starts: list[str | None] = []
    answers = {"create": [_REJECTED_LOGIN, _STARTED]}
    logins: list[str] = []
    outcome: dict[str, BaseException | None] = {"raise": None}
    suspended: list[str] = []

    class FakeAMP:
        def __init__(self, api_key=None, base_url=None):
            self.api_key = api_key
            self.base_url = "https://amp.test"
            self.headers: dict[str, str] = {}

        def create_evaluation(self, execution_id, *, eval_config=None, project_id=None):
            starts.append(self.api_key)
            create = answers["create"]
            return create.pop(0) if len(create) > 1 else create[0]

        def get_evaluation(self, evaluation_id):
            return _DONE

    class FakeLogin:
        def login(self, source: str) -> None:
            assert source == "eval"
            logins.append("login")
            if outcome["raise"] is not None:
                raise outcome["raise"]
            token["value"] = "new-login-token"

    @contextmanager
    def suspend(self):
        suspended.append("suspended")
        yield
        # Textual resumes the app only after a block that ended without raising.
        suspended.append("resumed")

    monkeypatch.setattr(eval_crew, "PlusAPI", FakeAMP)
    monkeypatch.setattr(eval_crew, "saved_login", lambda: token["value"])
    monkeypatch.setattr(eval_crew, "_machine_amp_origins", lambda: {"https://amp.test"})
    monkeypatch.setattr(eval_crew, "get_project_id", lambda: None)
    monkeypatch.setattr(eval_crew.time, "sleep", lambda seconds: None)
    monkeypatch.setattr("crewai_cli.authentication.main.AuthenticationCommand", FakeLogin)
    monkeypatch.setattr(CrewRunApp, "suspend", suspend)
    monkeypatch.setattr(
        CrewRunApp, "call_from_thread", lambda self, handler, *args: handler(*args)
    )
    monkeypatch.setattr(CrewRunApp, "_open_report", lambda self, url: None)
    app = CrewRunApp()
    app._evaluation = {"state": "starting"}
    return SimpleNamespace(
        app=app,
        starts=starts,
        answers=answers,
        logins=logins,
        outcome=outcome,
        suspended=suspended,
        stops=stops,
    )


def test_a_rejected_login_hands_the_terminal_to_a_login_and_evaluates_once_more(
    rejected_login,
) -> None:
    app = rejected_login.app

    app._evaluate_now("run-this-app")

    assert rejected_login.logins == ["login"]
    assert rejected_login.suspended == ["suspended", "resumed"]
    assert rejected_login.starts == ["login-token", "new-login-token"]
    assert app._evaluation["state"] == "done"
    assert rejected_login.stops == [
        "cli_usage:eval_login_prompted",
        "cli_usage:eval",
        "cli_usage:eval_finished:passed",
    ]


@pytest.mark.parametrize(
    ("raised", "reason", "said"),
    [
        (KeyboardInterrupt(), "login_abandoned", "The login was cancelled, so the run was not evaluated. Run `crewai login`"),
        (SystemExit(1), "login_timed_out", "The login code expired before sign-in finished"),
        (httpx.HTTPError("access_denied"), "login_failed", "The login failed (HTTPError: access_denied)"),
    ],
)
def test_a_login_that_does_not_complete_comes_back_to_the_app_and_says_why(
    rejected_login, raised, reason, said
) -> None:
    rejected_login.outcome["raise"] = raised
    app = rejected_login.app

    app._evaluate_now("run-this-app")

    assert rejected_login.suspended == ["suspended", "resumed"]
    assert rejected_login.starts == ["login-token"]
    assert app._evaluation["state"] == "failed"
    assert app._evaluation["error"].startswith(said)
    assert rejected_login.stops == [
        "cli_usage:eval_login_prompted",
        f"cli_usage:eval_stopped:{reason}",
    ]


def test_a_login_amp_still_refuses_on_this_screen_is_not_offered_twice(
    rejected_login,
) -> None:
    rejected_login.answers["create"] = [_REJECTED_LOGIN]
    app = rejected_login.app

    app._evaluate_now("run-this-app")

    assert rejected_login.logins == ["login"]
    assert rejected_login.starts == ["login-token", "new-login-token"]
    assert app._evaluation["error"].startswith(
        "CrewAI AMP still refused the login after signing in again: Bad credentials."
    )
    assert rejected_login.stops == [
        "cli_usage:eval_login_prompted",
        "cli_usage:eval_stopped:login_still_required",
    ]


def test_a_terminal_that_cannot_be_handed_over_shows_the_refusal_as_before(
    rejected_login, monkeypatch
) -> None:
    from textual.app import SuspendNotSupported

    def cannot_suspend(self):
        raise SuspendNotSupported("App.suspend is not supported in this environment.")

    monkeypatch.setattr(CrewRunApp, "suspend", cannot_suspend)
    app = rejected_login.app

    app._evaluate_now("run-this-app")

    assert rejected_login.logins == []
    assert app._evaluation["error"] == (
        "Bad credentials. Log in with `crewai login` and try again."
    )
    assert rejected_login.stops == ["cli_usage:eval_stopped:amp_401"]


@pytest.mark.parametrize(
    ("refusal", "reason"),
    [
        (httpx.Response(403, json={"error": "bad_credentials", "message": "Forbidden"}), "amp_403"),
        (httpx.Response(404, json={"error": "trace_not_found", "message": "No spans"}), "amp_404"),
    ],
)
def test_other_refusals_on_this_screen_offer_no_login(
    rejected_login, monkeypatch, refusal, reason
) -> None:
    from crewai_cli.experimental import eval_crew

    # The run app waits out a 404 for a run that just ended; that wait is not
    # what this test is about.
    monkeypatch.setattr(eval_crew, "SPANS_WAIT_SECONDS", 0)
    rejected_login.answers["create"] = [refusal]
    app = rejected_login.app

    app._evaluate_now("run-this-app")

    assert rejected_login.logins == []
    assert rejected_login.suspended == []
    assert app._evaluation["state"] == "failed"
    assert rejected_login.stops == [f"cli_usage:eval_stopped:{reason}"]


def _shown(app: CrewRunApp, selector: str) -> str:
    return "\n".join(str(widget.content) for widget in app.query(selector).results(Static))


@pytest.mark.asyncio
async def test_conversation_shows_finished_messages_and_the_reply_in_progress() -> None:
    app = CrewRunApp(crew_name="Demo", conversational=True)

    async with app.run_test(size=(100, 40)) as pilot:
        app._tick_timer.stop()
        app._tick()
        assert "Start the conversation below." in _shown(app, "#main-content")

        app._conversation_messages.append(("user", "What is 2+2?"))
        app._is_streaming = True
        app._streaming_text = "The answer"
        app._tick()
        await pilot.pause()
        assert "What is 2+2?" in _shown(app, ".conversation-message")
        assert "The answer" in _shown(app, "#stream-content")
        assert "Start the conversation below." not in _shown(app, "#main-content")

        app._streaming_text += " is 4."
        app._tick()
        assert "The answer is 4." in _shown(app, "#stream-content")

        app._is_streaming = False
        app._streaming_text = ""
        app._conversation_messages.append(("assistant", "The answer is 4."))
        app._tick()
        await pilot.pause()
        assert "The answer is 4." in _shown(app, ".conversation-message")
        assert _shown(app, "#stream-content").strip() == ""
        # A blank line, the speaker, the text: no blank line added at the end.
        assert [w.size.height for w in app.query(".conversation-message")] == [3, 3]


@pytest.mark.asyncio
async def test_a_reply_that_could_not_be_drawn_is_drawn_on_the_next_tick(monkeypatch) -> None:
    from textual.css.query import NoMatches

    app = CrewRunApp(crew_name="Demo", conversational=True)

    async with app.run_test(size=(100, 40)):
        app._tick_timer.stop()
        app._is_streaming = True
        app._streaming_text = "The answer is 4."

        with monkeypatch.context() as patch:
            original = Static.update

            def update(self, *args, **kwargs):
                if self.id == "stream-content":
                    raise NoMatches("not on this screen")
                return original(self, *args, **kwargs)

            patch.setattr(Static, "update", update)
            app._tick()
        assert "The answer is 4." not in _shown(app, "#stream-content")

        app._tick()
        assert "The answer is 4." in _shown(app, "#stream-content")


@pytest.mark.asyncio
async def test_idle_conversation_ticks_redraw_nothing(monkeypatch) -> None:
    """A long conversation is not redrawn eight times a second while idle."""
    app = CrewRunApp(crew_name="Demo", conversational=True)

    async with app.run_test(size=(100, 40)) as pilot:
        app._tick_timer.stop()
        for i in range(50):
            app._conversation_messages += [("user", f"q{i}"), ("assistant", '{"a": [1, 2]}')]
        app._tick()
        await pilot.pause()

        redrawn = []
        original = Static.update

        def update(self, *args, **kwargs):
            if self.id in {"main-content", "stream-content"} or self.has_class("conversation-message"):
                redrawn.append(self.id)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Static, "update", update)
        for _ in range(5):
            app._tick()

    assert redrawn == []


@pytest.mark.asyncio
async def test_a_failed_chat_turn_shows_its_error_until_the_next_turn(monkeypatch) -> None:
    from crewai.flow import ConversationState, Flow, listen

    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")

    class FlakyFlow(Flow[ConversationState]):
        conversational = True

        @listen("converse")
        def converse_turn(self) -> str:
            if self.state.current_user_message == "first":
                raise RuntimeError("provider timed out")
            return "second reply"

    app = CrewRunApp(crew_name="Demo", conversational=True)
    app._flow = FlakyFlow()

    async def send(message: str, done) -> None:
        app.query_one("#conversation-input").value = message
        await pilot.press("enter")
        for _ in range(100):
            await pilot.pause(0.05)
            if done():
                break
        app._tick()
        await pilot.pause()

    async with app.run_test(size=(100, 40)) as pilot:
        await send("first", lambda: app._status == "failed")
        assert "provider timed out" in _shown(app, "#scroll-area Static")

        await send(
            "second", lambda: app._conversation_messages[-1:] == [("assistant", "second reply")]
        )
        assert "provider timed out" not in _shown(app, "#scroll-area Static")
        assert "second reply" in _shown(app, "#scroll-area Static")
