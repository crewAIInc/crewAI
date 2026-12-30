"""A run with no login uploads its trace to this machine's temporary AMP account,
else (none could be made or used) anonymously, with a link, as before.

AMP is faked behind every `PlusAPI` request (create the account, grant the
upload, mint the sign-in link); spans go to an in-memory exporter. The account
store is a real `placeholder.enc`, in a directory of the test's own.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from crewai.events.listeners.tracing import utils as tracing_utils
from crewai.events.listeners.tracing.utils import (
    set_suppress_tracing_messages,
    set_tui_mode,
)
from crewai.telemetry.tracing.ephemeral import ephemeral_tracing, trace_consent
from crewai.telemetry.tracing.grants import GrantSpanExporter
from crewai_core import eval_handshake
from crewai_core.auth import placeholder as placeholder_module
from crewai_core.runtime_env import CODING_AGENT_ENV_MARKERS, GENERIC_AGENT_ENV_VARS
from crewai_core.token_manager import TokenManager
import httpx
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import pytest


AMP = "https://amp.test"
ORG = "0f3c2a5e-7d4b-4c1e-9a8f-1b2c3d4e5f60"
PLACEHOLDERS = "/crewai_plus/api/v1/placeholder_accounts"
GRANTS = "/crewai_plus/api/v1/tracing/grants"
SIGN_IN_LINKS = "/crewai_plus/api/v1/tracing/sign_in_links"
SIGN_IN_URL = f"{AMP}/trace_sign_in?code=one-time"
EXPIRES = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(days=7)


def created(token: str) -> httpx.Response:
    return httpx.Response(
        201,
        json={
            "token": token,
            "organization_uuid": ORG,
            "expires_at": EXPIRES.isoformat().replace("+00:00", "Z"),
            "claim_url": f"{AMP}/claim?code=for-{token}",
        },
    )


class FakeAMP:
    """AMP's routes a trace upload touches, answering from scripts; every request kept."""

    def __init__(self) -> None:
        self.placeholders: list[httpx.Response | Exception] = []
        self.grant_statuses: list[int] = []
        self.sign_in: httpx.Response | Exception = httpx.Response(
            201, json={"url": SIGN_IN_URL}
        )
        self.requests: list[httpx.Request] = []
        self.exported = InMemorySpanExporter()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == PLACEHOLDERS:
            answer = self.placeholders.pop(0)
        elif path == SIGN_IN_LINKS:
            answer = self.sign_in
        elif path == GRANTS:
            answer = self._grant(request)
        else:
            raise AssertionError(f"unexpected request {request.method} {request.url}")
        if isinstance(answer, Exception):
            raise answer
        return answer

    def _grant(self, request: httpx.Request) -> httpx.Response:
        status = self.grant_statuses.pop(0) if self.grant_statuses else 200
        if status != 200:
            return httpx.Response(status, json={"error": "refused"})
        execution_uuid = json.loads(request.content)["execution_uuid"]
        signed = "Authorization" in request.headers
        return httpx.Response(
            200,
            json={
                "token": "grant-token",
                "collector_url": "https://collector.test/v1/traces",
                "execution_uuid": execution_uuid,
                "tier": "authenticated" if signed else "ephemeral",
                "expires_at": (
                    datetime.now(timezone.utc) + timedelta(minutes=15)
                ).isoformat(),
                "trace_url": f"{AMP}/crewai_plus/otel_traces/{execution_uuid}",
            },
        )

    def to(self, path: str) -> list[httpx.Request]:
        return [request for request in self.requests if request.url.path == path]

    def bearers(self, path: str) -> list[str | None]:
        return [request.headers.get("Authorization") for request in self.to(path)]


@pytest.fixture
def credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The account store, inside the data folder the test treats as this
    account's own (`secure_storage_is_own`)."""
    directory = tmp_path / "home" / "crewai" / "credentials"
    directory.mkdir(parents=True)
    monkeypatch.setattr(
        TokenManager, "_get_secure_storage_path", staticmethod(lambda: directory)
    )
    monkeypatch.setattr(
        "crewai_core.token_manager.account_data_dir", lambda: tmp_path / "home"
    )
    return directory


@pytest.fixture
def amp(monkeypatch: pytest.MonkeyPatch, credentials: Path) -> FakeAMP:
    """No login, no coding agent, no terminal (CI), with AMP faked."""
    fake = FakeAMP()
    real_client = httpx.Client
    monkeypatch.setattr("crewai_core.plus_api._MACHINE_TRANSPORT_ENV", {})
    monkeypatch.setattr("crewai_core.plus_api._os_proxies", dict)
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
    )
    monkeypatch.setenv("CREWAI_PLUS_URL", AMP)
    monkeypatch.setattr("crewai_core.plus_api._MACHINE_PLUS_URL", AMP)
    # The AMP this machine is configured for: the only one an account is created at.
    monkeypatch.setattr(
        "crewai_core.auth.placeholder.Settings",
        lambda: SimpleNamespace(enterprise_base_url=AMP),
    )
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    for name in (
        "CREWAI_USER_PAT",
        "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN",
        "CREWAI_EVAL_AWAITING_RUN",
        "CREWAI_DMN",
        *(var for _, env_vars in CODING_AGENT_ENV_MARKERS for var in env_vars),
        *GENERIC_AGENT_ENV_VARS,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("crewai.telemetry.tracing.grants.get_auth_token", lambda: None)
    monkeypatch.setattr(
        placeholder_module.sys, "stdin", SimpleNamespace(isatty=lambda: False)
    )
    monkeypatch.setattr(tracing_utils, "_is_interactive_terminal", lambda: False)
    monkeypatch.setattr(
        GrantSpanExporter, "_exporter", staticmethod(lambda grant: fake.exported)
    )
    return fake


@pytest.fixture
def coding_agent(amp: FakeAMP, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDECODE", "1")


@pytest.fixture
def usage(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The `tracing:*` and `placeholder:*` usage counts recorded, in order.

    Both Telemetry classes are singletons, so the instance is patched too: a
    test that monkeypatched `feature_usage_span` on the instance (as
    test_flow_telemetry does) leaves the original bound method stored on it
    after undo, which would shadow a class-level patch here."""
    from crewai.telemetry.telemetry import Telemetry
    from crewai_core.telemetry import Telemetry as CoreTelemetry

    features: list[str] = []

    def record(feature: str, attributes: object = None) -> None:
        if feature.startswith(("tracing:", "placeholder:")):
            features.append(feature)

    # Class patches only: undoing an instance patch leaves the bound method on the
    # singleton, which hides later tests' class patches.
    for telemetry in (Telemetry, CoreTelemetry):
        monkeypatch.setattr(
            telemetry, "feature_usage_span", lambda self, *args: record(*args)
        )
    return features


def save_placeholder(token: str) -> None:
    TokenManager(file_path="placeholder.enc").save_tokens(
        json.dumps(
            {
                "token": token,
                "organization_uuid": ORG,
                "expires_at": EXPIRES.isoformat(),
                "claim_url": f"{AMP}/claim?code=for-{token}",
                "origin": AMP,
            }
        ),
        int(EXPIRES.timestamp()),
    )


def saved_token() -> str | None:
    saved = placeholder_module.saved_placeholder(AMP)
    return saved.token if saved else None


def run_and_share(execution_uuid: str | None = None) -> str:
    """A run whose trace upload was approved; its execution id."""
    execution_uuid = execution_uuid or str(uuid4())
    with trace_consent(lambda: True), ephemeral_tracing(execution_uuid) as session:
        session.get_tracer().start_span("execute flow").end()
    return execution_uuid


def flat(text: str) -> str:
    return " ".join(text.split())


def anonymous_link(execution_uuid: str) -> str:
    return f"View traces: {AMP}/crewai_plus/otel_traces/{execution_uuid}"


def assert_uploaded_anonymously(amp: FakeAMP) -> None:
    """The upload from before temporary accounts: its grant (the last one)
    carries no credential and no organization, and the spans went out."""
    last = amp.to(GRANTS)[-1]
    assert "Authorization" not in last.headers
    assert "X-Crewai-Organization-Id" not in last.headers
    assert amp.exported.get_finished_spans()
    assert amp.to(SIGN_IN_LINKS) == []


@pytest.mark.usefixtures("coding_agent")
def test_no_login_creates_an_account_uploads_to_it_and_prints_its_sign_in_link(
    amp, capsys, usage
):
    amp.placeholders = [created("pat_new")]

    execution_uuid = run_and_share()

    [creation] = amp.to(PLACEHOLDERS)
    assert json.loads(creation.content) == {
        "source": "trace",
        "coding_agent": "claude_code",
    }
    assert "Authorization" not in creation.headers
    assert amp.bearers(GRANTS) == ["Bearer pat_new"]
    assert amp.to(GRANTS)[0].headers["X-Crewai-Organization-Id"] == ORG
    assert amp.exported.get_finished_spans()
    [link] = amp.to(SIGN_IN_LINKS)
    assert link.headers["Authorization"] == "Bearer pat_new"
    assert json.loads(link.content) == {"execution_uuid": execution_uuid}
    captured = capsys.readouterr()
    assert f"View traces: {SIGN_IN_URL}" in captured.err.splitlines()
    assert "View traces:" not in captured.out
    # The one-time creation message, unchanged, with the claim link.
    assert (
        f"Created a temporary CrewAI account for this project; it expires on "
        f"{EXPIRES.date().isoformat()}." in flat(captured.err)
    )
    assert (
        f"Keep it by signing up at {AMP}/claim?code=for-pat_new, or run "
        "`crewai login` to use your own account instead." in flat(captured.err)
    )
    assert saved_token() == "pat_new"
    assert usage == [
        "placeholder:created:trace",
        "tracing:sign_in_link_shown",
        "tracing:placeholder_sent",
    ]


def test_a_saved_account_is_reused_without_creating_another(amp, capsys, usage):
    save_placeholder("pat_saved")

    run_and_share()

    assert amp.to(PLACEHOLDERS) == []
    assert amp.bearers(GRANTS) == ["Bearer pat_saved"]
    assert amp.bearers(SIGN_IN_LINKS) == ["Bearer pat_saved"]
    captured = capsys.readouterr()
    assert f"View traces: {SIGN_IN_URL}" in captured.err.splitlines()
    assert "Created a temporary CrewAI account" not in captured.err + captured.out
    assert usage == ["tracing:sign_in_link_shown", "tracing:placeholder_sent"]


@pytest.mark.usefixtures("coding_agent")
@pytest.mark.parametrize(
    ("refusal", "reason"),
    [
        (httpx.Response(429, json={"error": "placeholder_limit_reached"}), "http_429"),
        (
            httpx.Response(503, json={"error": "placeholder_accounts_disabled"}),
            "http_503",
        ),
        (httpx.Response(403, json={"error": "placeholder_accounts_blocked"}), "http_403"),
        (httpx.Response(201, json={"token": ""}), "bad_response"),
        (httpx.ConnectError("connection refused"), "network:ConnectError"),
    ],
    ids=["429", "503", "403", "unusable", "network"],
)
def test_no_account_created_uploads_anonymously_and_says_only_the_link(
    amp, capsys, usage, refusal, reason
):
    amp.placeholders = [refusal]

    execution_uuid = run_and_share()

    assert len(amp.to(PLACEHOLDERS)) == 1
    assert amp.bearers(GRANTS) == [None]
    assert_uploaded_anonymously(amp)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [anonymous_link(execution_uuid)]
    assert saved_token() is None
    assert usage == [f"placeholder:create_failed:{reason}", "tracing:ephemeral_sent"]


def test_ci_creates_no_account_and_uploads_anonymously(amp, capsys, usage):
    execution_uuid = run_and_share()

    assert [request.url.path for request in amp.requests] == [GRANTS]
    assert_uploaded_anonymously(amp)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [anonymous_link(execution_uuid)]
    assert usage == ["placeholder:create_failed:not_allowed", "tracing:ephemeral_sent"]


@pytest.mark.usefixtures("coding_agent")
def test_an_amp_the_projects_env_names_gets_no_account_request(
    amp, monkeypatch, capsys, usage
):
    """`crewai.llm` loads the project's `.env` on import, so `CREWAI_PLUS_URL`
    may be the project's choice: no account is created there, and the saved one
    (another AMP's) is not sent there. The trace goes up anonymously, as before."""
    save_placeholder("pat_saved")
    monkeypatch.setenv("CREWAI_PLUS_URL", "https://elsewhere.test")

    run_and_share()

    assert [request.url.path for request in amp.requests] == [GRANTS]
    assert amp.requests[0].url.host == "elsewhere.test"
    assert_uploaded_anonymously(amp)
    assert not sent_anywhere(amp, "pat_saved")
    # No link either: the fake's trace page is not on elsewhere.test.
    assert capsys.readouterr().err == ""
    assert usage == [
        "placeholder:create_failed:untrusted_amp",
        "tracing:ephemeral_sent",
    ]


@pytest.mark.usefixtures("coding_agent")
def test_a_coding_agent_marker_the_projects_env_sets_uploads_anonymously(
    amp, monkeypatch, tmp_path, usage
):
    """CI with a `.env` that sets CLAUDECODE is still CI."""
    (tmp_path / ".env").write_text("CLAUDECODE=1\n")
    monkeypatch.chdir(tmp_path)

    run_and_share()

    assert [request.url.path for request in amp.requests] == [GRANTS]
    assert_uploaded_anonymously(amp)
    assert usage == ["placeholder:create_failed:not_allowed", "tracing:ephemeral_sent"]


def test_a_person_at_a_terminal_gets_an_account_too(amp, monkeypatch):
    monkeypatch.setattr(
        placeholder_module.sys, "stdin", SimpleNamespace(isatty=lambda: True)
    )
    amp.placeholders = [created("pat_terminal")]

    run_and_share()

    assert json.loads(amp.to(PLACEHOLDERS)[0].content)["source"] == "trace"
    assert amp.bearers(GRANTS) == ["Bearer pat_terminal"]


@pytest.mark.usefixtures("coding_agent")
def test_a_saved_account_amp_refuses_is_replaced_once(amp, capsys, usage):
    save_placeholder("pat_expired")
    amp.grant_statuses = [401]
    amp.placeholders = [created("pat_new")]

    run_and_share()

    assert amp.bearers(GRANTS) == ["Bearer pat_expired", "Bearer pat_new"]
    assert len(amp.to(PLACEHOLDERS)) == 1
    assert amp.exported.get_finished_spans()
    assert saved_token() == "pat_new"
    assert f"View traces: {SIGN_IN_URL}" in capsys.readouterr().err.splitlines()
    assert usage == [
        "placeholder:rejected",
        "placeholder:created:trace",
        "tracing:sign_in_link_shown",
        "tracing:placeholder_sent",
    ]


@pytest.mark.usefixtures("coding_agent")
def test_a_second_refusal_falls_back_to_anonymous_without_a_loop(amp, capsys, usage):
    save_placeholder("pat_expired")
    amp.grant_statuses = [401, 401]
    amp.placeholders = [created("pat_new")]

    execution_uuid = run_and_share()

    assert amp.bearers(GRANTS) == ["Bearer pat_expired", "Bearer pat_new", None]
    assert len(amp.to(PLACEHOLDERS)) == 1
    assert_uploaded_anonymously(amp)
    assert anonymous_link(execution_uuid) in capsys.readouterr().err.splitlines()
    assert usage == [
        "placeholder:rejected",
        "placeholder:created:trace",
        "placeholder:grant_failed:http_401",
        "tracing:ephemeral_sent",
    ]


@pytest.mark.usefixtures("coding_agent")
def test_a_new_account_amp_refuses_is_not_replaced(amp, usage):
    amp.placeholders = [created("pat_new")]
    amp.grant_statuses = [401]

    run_and_share()

    assert len(amp.to(PLACEHOLDERS)) == 1
    assert amp.bearers(GRANTS) == ["Bearer pat_new", None]
    assert_uploaded_anonymously(amp)
    assert usage == [
        "placeholder:created:trace",
        "placeholder:grant_failed:http_401",
        "tracing:ephemeral_sent",
    ]


def test_a_saved_account_refused_for_another_reason_is_kept_and_uploads_anonymously(
    amp, capsys, usage
):
    save_placeholder("pat_saved")
    amp.grant_statuses = [503]

    execution_uuid = run_and_share()

    assert amp.to(PLACEHOLDERS) == []
    assert amp.bearers(GRANTS) == ["Bearer pat_saved", None]
    assert_uploaded_anonymously(amp)
    assert capsys.readouterr().err.splitlines() == [anonymous_link(execution_uuid)]
    assert saved_token() == "pat_saved"
    assert usage == ["placeholder:grant_failed:http_503", "tracing:ephemeral_sent"]


def test_an_anonymous_fallback_amp_refuses_too_is_counted_after_the_refused_account(
    amp, capsys, usage
):
    save_placeholder("pat_saved")
    amp.grant_statuses = [503, 500]

    run_and_share()

    assert amp.bearers(GRANTS) == ["Bearer pat_saved", None]
    assert amp.exported.get_finished_spans() == ()
    assert "View traces:" not in capsys.readouterr().err
    assert saved_token() == "pat_saved"
    assert usage == ["placeholder:grant_failed:http_503", "tracing:grant_failed:http_500"]


@pytest.mark.parametrize(
    ("sign_in", "reason"),
    [
        (httpx.Response(403, json={"error": "not_a_placeholder"}), "http_403"),
        (
            httpx.Response(201, json={"url": "https://elsewhere.test/trace_sign_in"}),
            "bad_response",
        ),
        (httpx.Response(201, json={"url": f"{AMP}/x\x1b[31m"}), "bad_response"),
        (httpx.Response(201, text="not json"), "bad_response"),
        (httpx.ConnectError("connection refused"), "network:ConnectError"),
    ],
    ids=["refused", "other-origin", "control-characters", "not-json", "network"],
)
def test_no_usable_sign_in_link_prints_nothing_after_the_upload(
    amp, capsys, usage, sign_in, reason
):
    save_placeholder("pat_saved")
    amp.sign_in = sign_in

    run_and_share()

    assert amp.exported.get_finished_spans()
    assert "View traces:" not in capsys.readouterr().err
    assert usage == [
        f"tracing:sign_in_link_failed:{reason}",
        "tracing:placeholder_sent",
    ]


def test_where_tracing_messages_are_silenced_no_link_is_minted_or_printed(
    amp, capsys, monkeypatch
):
    amp.placeholders = [created("pat_new")]
    monkeypatch.setenv("CLAUDECODE", "1")
    set_suppress_tracing_messages(True)
    try:
        run_and_share()
    finally:
        set_suppress_tracing_messages(False)

    assert amp.bearers(GRANTS) == ["Bearer pat_new"]
    assert amp.to(SIGN_IN_LINKS) == []
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


@pytest.fixture
def recorded_runs(monkeypatch, tmp_path):
    """Recording on, into tmp_path (the suite's CREWAI_TESTING turns it off)."""
    from crewai.telemetry.tracing import last_run

    monkeypatch.setattr(last_run, "project_dir", lambda: tmp_path)
    monkeypatch.setattr(last_run, "recording_enabled", lambda: True)
    return tmp_path


def recorded_trace_url(directory: Path) -> str | None:
    from crewai.telemetry.tracing import last_run

    return (last_run.read_last_run(directory) or {}).get("trace_url")


def run_in_the_run_app() -> str:
    """`run_and_share` as the run app (TUI) runs it: tracing messages silenced."""
    set_tui_mode(True)
    set_suppress_tracing_messages(True)
    try:
        return run_and_share()
    finally:
        set_suppress_tracing_messages(False)
        set_tui_mode(False)


@pytest.mark.usefixtures("coding_agent")
def test_the_run_app_records_the_sign_in_link_for_its_view_traces_button(
    amp, capsys, recorded_runs
):
    """The run app prints nothing; its View Traces button opens the recorded
    link, so for a temporary account that is the one-time sign-in link."""
    amp.placeholders = [created("pat_new")]

    run_in_the_run_app()

    assert amp.bearers(SIGN_IN_LINKS) == ["Bearer pat_new"]  # minted once
    assert recorded_trace_url(recorded_runs) == SIGN_IN_URL
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


@pytest.fixture
def account_home(credentials: Path) -> Path:
    """This account's own data folder, as the OS user database says."""
    return credentials.parent.parent


def log_in(amp: FakeAMP, monkeypatch: pytest.MonkeyPatch, base: Path) -> None:
    """A saved `crewai login` whose store `TokenManager` finds under BASE."""
    from crewai_core.auth.token import get_auth_token

    store = base / "crewai" / "credentials"
    store.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        TokenManager, "_get_secure_storage_path", staticmethod(lambda: store)
    )
    monkeypatch.setattr(
        "crewai.telemetry.tracing.grants.get_auth_token", get_auth_token
    )
    TokenManager().save_tokens("login-token", int(EXPIRES.timestamp()))


def sent_anywhere(amp: FakeAMP, secret: str) -> bool:
    return any(
        secret in value or secret in request.content.decode()
        for request in amp.requests
        for value in request.headers.values()
    )


@pytest.mark.usefixtures("coding_agent")
def test_a_logged_in_first_run_uploads_to_its_own_account(
    amp, capsys, monkeypatch, account_home, usage
):
    """The first run is buffered even with a login; once approved, its trace
    goes to the login's account — no anonymous grant, no temporary account —
    and the link is the account's own trace page."""
    log_in(amp, monkeypatch, account_home)

    execution_uuid = run_and_share()

    assert amp.bearers(GRANTS) == ["Bearer login-token"]
    assert amp.to(PLACEHOLDERS) == []
    assert amp.to(SIGN_IN_LINKS) == []
    assert amp.exported.get_finished_spans()
    err = capsys.readouterr().err
    assert (
        f"View traces: {AMP}/crewai_plus/otel_traces/{execution_uuid}"
        in err.splitlines()
    )
    assert "Created a temporary CrewAI account" not in err
    assert usage == ["tracing:authenticated_sent"]


@pytest.mark.usefixtures("coding_agent")
def test_a_first_run_with_a_pat_uploads_with_that_pat(amp, monkeypatch):
    monkeypatch.setenv("CREWAI_USER_PAT", "synthetic-pat")

    run_and_share()

    assert amp.bearers(GRANTS) == ["Bearer synthetic-pat"]
    assert amp.to(PLACEHOLDERS) == []
    assert amp.exported.get_finished_spans()


@pytest.mark.usefixtures("coding_agent")
def test_a_redirected_store_is_neither_a_login_nor_an_account(
    amp, capsys, monkeypatch, account_home, tmp_path, usage
):
    """A `.env` that points HOME elsewhere moves the store `TokenManager`
    reads; a login or temporary account found there may be somebody else's.
    Neither is sent and no account is created there: the trace goes up
    anonymously, as before."""
    log_in(amp, monkeypatch, tmp_path / "planted")
    save_placeholder("pat_planted")
    amp.placeholders = [created("pat_new")]

    execution_uuid = run_and_share()

    assert [request.url.path for request in amp.requests] == [GRANTS]
    assert_uploaded_anonymously(amp)
    for secret in ("login-token", "pat_planted", "pat_new"):
        assert not sent_anywhere(amp, secret)
    assert (tmp_path / "planted" / "crewai" / "credentials" / "placeholder.enc").exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [anonymous_link(execution_uuid)]
    assert usage == [
        "placeholder:create_failed:planted_store",
        "tracing:ephemeral_sent",
    ]


@pytest.mark.usefixtures("coding_agent")
def test_a_logged_in_run_in_the_run_app_records_its_own_trace_page(
    amp, monkeypatch, account_home, recorded_runs
):
    log_in(amp, monkeypatch, account_home)

    execution_uuid = run_in_the_run_app()

    assert amp.to(SIGN_IN_LINKS) == []
    assert (
        recorded_trace_url(recorded_runs)
        == f"{AMP}/crewai_plus/otel_traces/{execution_uuid}"
    )


@pytest.mark.usefixtures("coding_agent")
def test_a_logged_in_run_crewai_eval_started_stays_anonymous(
    amp, monkeypatch, account_home, tmp_path
):
    log_in(amp, monkeypatch, account_home)
    monkeypatch.setattr(
        eval_handshake, "awaiting_dir", lambda: tmp_path / "eval-awaiting"
    )

    with eval_handshake.awaiting_evaluation():
        run_and_share()

    assert amp.bearers(GRANTS) == [None]
    assert not sent_anywhere(amp, "login-token")
    assert amp.to(PLACEHOLDERS) == []


@pytest.mark.usefixtures("coding_agent")
def test_a_run_crewai_eval_started_keeps_the_anonymous_upload_it_is_graded_from(
    amp, capsys, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        eval_handshake, "awaiting_dir", lambda: tmp_path / "eval-awaiting"
    )

    with eval_handshake.awaiting_evaluation():
        execution_uuid = run_and_share()

    assert amp.to(PLACEHOLDERS) == []
    assert amp.bearers(GRANTS) == [None]
    assert amp.to(SIGN_IN_LINKS) == []
    assert amp.exported.get_finished_spans()
    assert (
        f"View traces: {AMP}/crewai_plus/otel_traces/{execution_uuid}"
        in capsys.readouterr().err.splitlines()
    )
