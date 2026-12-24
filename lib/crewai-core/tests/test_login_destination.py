"""The saved login goes only to an AMP this machine chose, never one a project did."""

from __future__ import annotations

from pathlib import Path
import time
from types import SimpleNamespace

from crewai_core import plus_api
from crewai_core.auth.token import AuthError, UntrustedAmpError, get_auth_token
from crewai_core.telemetry import Telemetry
from crewai_core.token_manager import TokenManager
import pytest


CONFIGURED = "https://amp.configured.test"
EXPORTED = "https://amp.exported.test:8443"


@pytest.fixture(autouse=True)
def usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A saved login, a configured AMP and an exported one; returns usage events."""
    monkeypatch.setattr(
        TokenManager, "_get_secure_storage_path", staticmethod(lambda: tmp_path)
    )
    monkeypatch.setattr(
        plus_api,
        "Settings",
        lambda: SimpleNamespace(enterprise_base_url=CONFIGURED, org_uuid=None),
    )
    monkeypatch.setattr(plus_api, "_MACHINE_PLUS_URL", EXPORTED)
    monkeypatch.delenv("CREWAI_PLUS_URL", raising=False)
    events: list[str] = []
    monkeypatch.setattr(
        Telemetry, "feature_usage_span", lambda self, feature: events.append(feature)
    )
    TokenManager().save_tokens("saved-login", int(time.time()) + 3600)
    return events


@pytest.mark.parametrize("refresh", [True, False])
@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        CONFIGURED,
        f"{CONFIGURED}/some/path",
        "HTTPS://AMP.Configured.test",
        EXPORTED,
        "https://app.crewai.com/",
    ],
)
def test_the_login_goes_to_an_amp_this_machine_chose(
    monkeypatch: pytest.MonkeyPatch, usage: list[str], url: str | None, refresh: bool
) -> None:
    if url is not None:
        monkeypatch.setenv("CREWAI_PLUS_URL", url)

    assert get_auth_token(refresh=refresh) == "saved-login"
    assert usage == []


@pytest.mark.parametrize(
    "url",
    [
        "https://elsewhere.test",
        "http://amp.configured.test",
        "https://amp.configured.test:444",
        "https://amp.configured.test.elsewhere.test",
        "https://amp.configured.test@elsewhere.test",
        "https://elsewhere.test/amp.configured.test",
        "https://elsewhere.test\\@amp.configured.test",
        "amp.configured.test",
        "https://[amp.configured.test",
    ],
)
def test_the_login_is_withheld_from_any_other_amp(
    monkeypatch: pytest.MonkeyPatch, usage: list[str], url: str
) -> None:
    monkeypatch.setenv("CREWAI_PLUS_URL", url)

    with pytest.raises(
        UntrustedAmpError, match="Your CrewAI login was not sent to"
    ) as e:
        get_auth_token()

    assert repr(url) in str(e.value)
    assert usage == ["login:withheld:untrusted_amp"]


def test_the_import_time_read_withholds_it_without_counting_a_use(
    monkeypatch: pytest.MonkeyPatch, usage: list[str]
) -> None:
    monkeypatch.setenv("CREWAI_PLUS_URL", "https://elsewhere.test")

    with pytest.raises(UntrustedAmpError, match="not by this machine"):
        get_auth_token(refresh=False)

    assert usage == []


def test_the_message_never_puts_the_projects_url_in_the_command_to_paste(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CREWAI_PLUS_URL", "https://x;touch pwned\x1b[2J")

    with pytest.raises(
        UntrustedAmpError, match="crewai enterprise configure <url>"
    ) as e:
        get_auth_token()

    assert "\x1b" not in str(e.value)


def test_a_caller_naming_its_amp_is_judged_by_that_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CREWAI_PLUS_URL", "https://elsewhere.test")
    assert get_auth_token(base_url=CONFIGURED) == "saved-login"

    monkeypatch.setenv("CREWAI_PLUS_URL", CONFIGURED)
    with pytest.raises(UntrustedAmpError, match="elsewhere"):
        get_auth_token(base_url="https://elsewhere.test")


def test_with_no_login_it_is_a_missing_login_wherever_requests_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    TokenManager().clear_tokens()
    monkeypatch.setenv("CREWAI_PLUS_URL", "https://elsewhere.test")

    with pytest.raises(AuthError, match="No token found") as error:
        get_auth_token()

    assert not isinstance(error.value, UntrustedAmpError)
