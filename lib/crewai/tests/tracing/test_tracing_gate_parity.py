"""`crewai traces status` (and `crewai doctor`) report tracing through
`crewai_core.user_data.is_tracing_enabled`; it must agree with the gate a run
actually applies, `should_enable_tracing`."""

from pathlib import Path

from crewai.events.listeners.tracing.utils import should_enable_tracing
from crewai_core import user_data
from crewai_core.eval_handshake import awaiting_evaluation
import pytest


USER_DATA = {
    "nothing recorded": None,
    "consented": {"trace_consent": True, "first_execution_done": True},
    "declined": {
        "trace_consent": False,
        "first_execution_done": True,
        "trace_consent_asked": True,
    },
    # Older versions wrote this for runs nobody was asked about, too.
    "legacy unasked decline": {"trace_consent": False, "first_execution_done": True},
}


@pytest.fixture
def isolated_user_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREWAI_STORAGE_DIR", "crewai_tracing_gate_parity")
    monkeypatch.setattr(
        "crewai_core.paths.appdirs.user_data_dir",
        lambda app, author: str(tmp_path / app),
    )
    monkeypatch.delenv("CREWAI_EVAL_AWAITING_RUN", raising=False)


@pytest.mark.usefixtures("isolated_user_data")
@pytest.mark.parametrize("env_value", [None, "true", "1", "TRUE", "false", "0"])
@pytest.mark.parametrize("recorded", list(USER_DATA))
def test_status_helper_matches_runtime_gate(
    monkeypatch: pytest.MonkeyPatch, env_value: str | None, recorded: str
) -> None:
    if env_value is None:
        monkeypatch.delenv("CREWAI_TRACING_ENABLED", raising=False)
    else:
        monkeypatch.setenv("CREWAI_TRACING_ENABLED", env_value)
    data = USER_DATA[recorded]
    if data is not None:
        user_data.update_user_data(data)

    assert user_data.is_tracing_enabled() is should_enable_tracing()


@pytest.mark.usefixtures("isolated_user_data")
def test_env_false_turns_tracing_off_despite_consent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_data.update_user_data(USER_DATA["consented"])
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")

    assert user_data.is_tracing_enabled() is False
    assert should_enable_tracing() is False


@pytest.mark.usefixtures("isolated_user_data")
def test_eval_run_is_traced_without_consent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`crewai eval`'s run is traced by design, so status must report it on.

    The runtime gate enables tracing for a run the eval handshake marks as
    awaited; the status helper only looked at the environment and consent, and
    reported tracing off for exactly the run the evaluation reads.
    """
    monkeypatch.setattr(
        "crewai_core.eval_handshake.awaiting_dir",
        lambda: tmp_path / "eval-awaiting",
    )
    monkeypatch.delenv("CREWAI_TRACING_ENABLED", raising=False)

    with awaiting_evaluation():
        assert should_enable_tracing() is True
        assert user_data.is_tracing_enabled() is True


@pytest.mark.usefixtures("isolated_user_data")
def test_eval_run_respects_an_explicit_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicit false is a real answer, and the handshake does not override it."""
    monkeypatch.setattr(
        "crewai_core.eval_handshake.awaiting_dir",
        lambda: tmp_path / "eval-awaiting",
    )
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")

    with awaiting_evaluation():
        assert should_enable_tracing() is False
        assert user_data.is_tracing_enabled() is False
