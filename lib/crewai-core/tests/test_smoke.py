"""Smoke tests for the crewai-core leaf modules."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from unittest.mock import Mock

from crewai_core import (
    constants,
    lock_store,
    paths,
    printer,
    project,
    user_data,
    version,
)
import pytest


def test_version_returns_string() -> None:
    v = version.get_crewai_version()
    assert isinstance(v, str) and v


def test_paths_creates_storage_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(
        "crewai_core.paths.appdirs.user_data_dir",
        lambda app, author: str(tmp_path / app),
    )
    out = paths.db_storage_path()
    assert Path(out).exists()


def test_constants_exposes_env_keys() -> None:
    assert constants.CREWAI_TRAINED_AGENTS_FILE_ENV == "CREWAI_TRAINED_AGENTS_FILE"


def test_printer_emits_when_not_suppressed(capsys: pytest.CaptureFixture[str]) -> None:
    printer.PRINTER.print("hello", color="green")
    out = capsys.readouterr().out
    assert "hello" in out


def test_printer_respects_suppression(capsys: pytest.CaptureFixture[str]) -> None:
    token = printer.set_suppress_console_output(True)
    try:
        printer.PRINTER.print("hidden")
    finally:
        printer._suppress_console_output.reset(token)  # type: ignore[arg-type]
    assert "hidden" not in capsys.readouterr().out


def test_lock_acquires_and_releases() -> None:
    with lock_store.lock("crewai_core.tests.smoke", timeout=5):
        pass


def test_user_data_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREWAI_STORAGE_DIR", "crewai_core_test_user_data")
    monkeypatch.setattr(
        "crewai_core.paths.appdirs.user_data_dir",
        lambda app, author: str(tmp_path / app),
    )
    user_data.update_user_data({"trace_consent": True, "first_execution_done": True})
    data = user_data._load_user_data()
    assert data == {"trace_consent": True, "first_execution_done": True}
    assert user_data.has_user_declined_tracing() is False
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "true")
    assert user_data.is_tracing_enabled() is True
    monkeypatch.delenv("CREWAI_TRACING_ENABLED", raising=False)
    assert (
        user_data.is_tracing_enabled() is True
    )  # consent alone enables (matches runtime)
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    assert user_data.is_tracing_enabled() is False  # env "no" beats consent


def test_user_data_decline_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CREWAI_STORAGE_DIR", "crewai_core_test_decline")
    monkeypatch.setattr(
        "crewai_core.paths.appdirs.user_data_dir",
        lambda app, author: str(tmp_path / app),
    )
    user_data.update_user_data(
        {
            "trace_consent": False,
            "first_execution_done": True,
            "trace_consent_asked": True,
        }
    )
    assert user_data.has_user_declined_tracing() is True
    monkeypatch.delenv("CREWAI_TRACING_ENABLED", raising=False)
    assert user_data.is_tracing_enabled() is False
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "true")
    assert user_data.is_tracing_enabled() is True  # env-var override (matches runtime)


def test_user_data_non_utf8_returns_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user-data file with invalid UTF-8 bytes is treated as corrupt, not fatal."""
    monkeypatch.setenv("CREWAI_STORAGE_DIR", "crewai_core_test_non_utf8")
    monkeypatch.setattr(
        "crewai_core.paths.appdirs.user_data_dir",
        lambda app, author: str(tmp_path / app),
    )
    user_data._user_data_file().write_bytes(b"\xff\xfe\x00\x00")
    assert user_data._load_user_data() == {}


@pytest.mark.parametrize("payload", ['["trace_consent"]', '"yes"', "42", "null"])
def test_user_data_non_object_json_returns_empty(
    payload: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid JSON that is not an object is corrupt for our purposes.

    Regression: ``_load_user_data`` returned the parsed list/str/int as-is,
    so ``has_user_declined_tracing`` crashed with AttributeError on
    ``.get`` and ``update_user_data`` on ``.update``.
    """
    monkeypatch.setenv("CREWAI_STORAGE_DIR", "crewai_core_test_non_object")
    monkeypatch.setattr(
        "crewai_core.paths.appdirs.user_data_dir",
        lambda app, author: str(tmp_path / app),
    )
    user_data._user_data_file().write_text(payload)
    assert user_data._load_user_data() == {}
    assert user_data.has_user_declined_tracing() is False
    user_data.update_user_data({"trace_consent": True})
    assert user_data._load_user_data() == {"trace_consent": True}


def test_unused_var_warning_silenced() -> None:
    # Touch os to keep the import (used by env-var fixtures above)
    assert os.environ is not None


def test_configured_project_definition_resolves_project_local_file(
    tmp_path: Path,
) -> None:
    definition = tmp_path / "crew.jsonc"
    definition.write_text("{}\n")

    resolved = project.configured_project_definition(
        "crew",
        pyproject_data={
            "tool": {
                "crewai": {
                    "type": "crew",
                    "definition": " crew.jsonc ",
                }
            }
        },
        project_root=tmp_path,
    )

    assert resolved == definition.resolve()


def test_configured_project_definition_rejects_project_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside-crew.jsonc"
    outside.write_text("{}\n")

    with pytest.raises(project.ProjectDefinitionError):
        project.configured_project_definition(
            "crew",
            pyproject_data={
                "tool": {
                    "crewai": {
                        "type": "crew",
                        "definition": "../outside-crew.jsonc",
                    }
                }
            },
            project_root=tmp_path,
        )


def test_configured_project_definition_rejects_non_string_definition(
    tmp_path: Path,
) -> None:
    with pytest.raises(project.ProjectDefinitionError, match="must be a string"):
        project.configured_project_definition(
            "crew",
            pyproject_data={
                "tool": {
                    "crewai": {
                        "type": "crew",
                        "definition": ["crew.jsonc"],
                    }
                }
            },
            project_root=tmp_path,
        )


def test_configured_project_definition_rejects_empty_definition(
    tmp_path: Path,
) -> None:
    with pytest.raises(project.ProjectDefinitionError, match="non-empty"):
        project.configured_project_definition(
            "crew",
            pyproject_data={
                "tool": {
                    "crewai": {
                        "type": "crew",
                        "definition": "  ",
                    }
                }
            },
            project_root=tmp_path,
        )


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "on", "  yes  "])
def test_core_telemetry_disabled_by_conventional_yes_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    from crewai_core.telemetry import Telemetry

    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", value)
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TRACKING", raising=False)
    assert Telemetry._is_telemetry_disabled() is True


@pytest.mark.parametrize("value", ["false", "0", "no", "off", ""])
def test_core_telemetry_stays_enabled_for_conventional_no_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    from crewai_core.telemetry import Telemetry

    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", value)
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TRACKING", raising=False)
    assert Telemetry._is_telemetry_disabled() is False


def test_core_telemetry_unrecognized_disable_value_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from crewai_core.telemetry import Telemetry

    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "maybe")
    Telemetry._warned_env_flags.clear()

    with caplog.at_level(logging.WARNING, logger="crewai_core.telemetry"):
        assert Telemetry._env_flag_enabled("CREWAI_DISABLE_TELEMETRY") is False
        assert Telemetry._env_flag_enabled("CREWAI_DISABLE_TELEMETRY") is False

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "CREWAI_DISABLE_TELEMETRY" in warnings[0].getMessage()
    assert "maybe" in warnings[0].getMessage()


def test_core_telemetry_never_installs_a_global_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Telemetry must leave the process-wide TracerProvider untouched.

    Installing it globally routed every OTel-instrumented library in the host
    process - HTTP servers, Redis clients, ORMs - to CrewAI's collector.
    """
    from crewai_core.telemetry import Telemetry
    import opentelemetry.trace as ot

    Telemetry._instance = None
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TRACKING", raising=False)

    before = ot.get_tracer_provider()
    telemetry = Telemetry()
    telemetry.set_tracer()
    after = ot.get_tracer_provider()

    assert after is before
    assert telemetry.trace_set is True


def test_core_telemetry_records_feature_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crewai_core.telemetry import Telemetry

    Telemetry._instance = None
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TRACKING", raising=False)

    tracer = Mock()
    span = Mock()
    tracer.start_span.return_value = span
    monkeypatch.setattr(
        "crewai_core.telemetry.TracerProvider",
        lambda **_kwargs: Mock(get_tracer=Mock(return_value=tracer)),
    )

    telemetry = Telemetry()
    telemetry.feature_usage_span("cli_usage:view_traces")

    tracer.start_span.assert_called_once_with("Feature Usage")
    span.set_attribute.assert_any_call("feature", "cli_usage:view_traces")
    span.end.assert_called_once()


def test_core_feature_span_keeps_only_what_the_feature_may_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each feature names what it may add. A key off its list — an id, run
    content, or a dimension every span already carries — is dropped, and a
    feature with no list sends nothing extra."""
    from crewai_core.telemetry import Telemetry

    Telemetry._instance = None
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TRACKING", raising=False)

    tracer = Mock()
    span = Mock()
    tracer.start_span.return_value = span
    monkeypatch.setattr(
        "crewai_core.telemetry.TracerProvider",
        lambda **_kwargs: Mock(get_tracer=Mock(return_value=tracer)),
    )
    offered = {
        "authenticated": "true",
        "execution_id": "run-1",
        "organization_id": "org-1",
        "feature": "someone_else",
        "crewai_version": "0.0.0",
    }

    telemetry = Telemetry()
    telemetry.feature_usage_span("cli_usage:eval", offered)
    sent = {call.args[0]: call.args[1] for call in span.set_attribute.call_args_list}
    assert sent["authenticated"] == "true"
    assert sent["feature"] == "cli_usage:eval"
    assert sent["crewai_version"] != "0.0.0"
    assert "execution_id" not in sent and "organization_id" not in sent

    span.set_attribute.reset_mock()
    telemetry.feature_usage_span("cli_usage:deploy", offered)
    sent = {call.args[0]: call.args[1] for call in span.set_attribute.call_args_list}
    assert "authenticated" not in sent and sent["feature"] == "cli_usage:deploy"


def test_core_models_span_carries_the_models_compared_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`cli_usage:eval_models` names the models and how many — provider/model
    names, not a run — and still drops an id or run content."""
    from crewai_core.telemetry import Telemetry

    Telemetry._instance = None
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TRACKING", raising=False)

    tracer = Mock()
    span = Mock()
    tracer.start_span.return_value = span
    monkeypatch.setattr(
        "crewai_core.telemetry.TracerProvider",
        lambda **_kwargs: Mock(get_tracer=Mock(return_value=tracer)),
    )

    Telemetry().feature_usage_span(
        "cli_usage:eval_models",
        {
            "authenticated": "true",
            "models": "openai/gpt-4o-mini,anthropic/claude-haiku-4-5",
            "models_count": "2",
            "evaluation_id": "ev-1",
            "organization_id": "org-1",
        },
    )

    sent = {call.args[0]: call.args[1] for call in span.set_attribute.call_args_list}
    assert sent["feature"] == "cli_usage:eval_models"
    assert sent["authenticated"] == "true"
    assert sent["models"] == "openai/gpt-4o-mini,anthropic/claude-haiku-4-5"
    assert sent["models_count"] == "2"
    assert "evaluation_id" not in sent and "organization_id" not in sent


def test_core_eval_spans_carry_target_and_eval_id_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`cli_usage:eval` keeps `target` and `eval_id`; every `eval_finished:*` and
    `eval_stopped:*` keeps `eval_id` alone; no other feature keeps either."""
    from crewai_core.telemetry import Telemetry

    monkeypatch.setattr(Telemetry, "_instance", None)
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TRACKING", raising=False)

    tracer = Mock()
    span = Mock()
    tracer.start_span.return_value = span
    monkeypatch.setattr(
        "crewai_core.telemetry.TracerProvider",
        lambda **_kwargs: Mock(get_tracer=Mock(return_value=tracer)),
    )
    offered = {
        "authenticated": "true",
        "target": "given_run",
        "eval_id": "0b0f6a3e-6f0e-4c56-9d3b-7a1b2c3d4e5f",
        "execution_id": "run-1",
        "error_class": "ImportError",
    }

    def sent_for(feature: str) -> dict[str, str]:
        span.set_attribute.reset_mock()
        Telemetry().feature_usage_span(feature, offered)
        sent = {
            call.args[0]: call.args[1] for call in span.set_attribute.call_args_list
        }
        sent_feature = sent.pop("feature")
        assert sent_feature == feature
        sent.pop("crewai_version")
        return sent

    assert sent_for("cli_usage:eval") == {
        "authenticated": "true",
        "target": "given_run",
        "eval_id": offered["eval_id"],
    }
    for feature in (
        "cli_usage:eval_finished:passed",
        "cli_usage:eval_finished:unknown",
        "cli_usage:eval_stopped:amp_403",
        "cli_usage:eval_stopped:untraced_after_run",
    ):
        assert sent_for(feature) == {"eval_id": offered["eval_id"]}, feature
    for feature in (
        "cli_usage:eval_ran_crew:no_traced_run",
        "cli_usage:eval_login_prompted",
        "cli_usage:evaluate",
        "cli_usage:run_stopped:script_failed",
    ):
        assert sent_for(feature) == {}, feature
    assert sent_for("cli_usage:run_stopped:load_failed") == {
        "error_class": "ImportError"
    }


def test_core_load_failed_stop_carries_its_error_class_and_no_other_stop_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`crewai run` names the class a project failed to load with on a
    `load_failed` stop, never the message; any other stop or start drops it."""
    from crewai_core.telemetry import Telemetry

    monkeypatch.setattr(Telemetry, "_instance", None)
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TRACKING", raising=False)

    tracer = Mock()
    span = Mock()
    tracer.start_span.return_value = span
    monkeypatch.setattr(
        "crewai_core.telemetry.TracerProvider",
        lambda **_kwargs: Mock(get_tracer=Mock(return_value=tracer)),
    )
    offered = {
        "error_class": "ImportError",
        "error_message": "acme_secret_project/agents/researcher.jsonc failed",
        "project_name": "acme_secret_project",
    }

    def sent_for(feature: str) -> dict[str, str]:
        span.set_attribute.reset_mock()
        Telemetry().feature_usage_span(feature, offered)
        return {
            call.args[0]: call.args[1] for call in span.set_attribute.call_args_list
        }

    sent = sent_for("cli_usage:run_stopped:load_failed")
    assert sent["feature"] == "cli_usage:run_stopped:load_failed"
    assert sent["error_class"] == "ImportError"
    assert "error_message" not in sent and "project_name" not in sent

    for feature in (
        "cli_usage:run_stopped:invalid_project",
        "cli_usage:run_stopped:script_failed",
        "cli_usage:run_started:json_crew",
    ):
        sent = sent_for(feature)
        assert sent["feature"] == feature
        assert set(sent) & set(offered) == set(), feature


def test_core_telemetry_records_flow_creation_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crewai_core.telemetry import Telemetry

    Telemetry._instance = None
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("CREWAI_DISABLE_TRACKING", raising=False)
    monkeypatch.setattr("crewai_core.version.get_crewai_version", lambda: "1.0.0")

    tracer = Mock()
    span = Mock()
    tracer.start_span.return_value = span
    monkeypatch.setattr(
        "crewai_core.telemetry.TracerProvider",
        lambda **_kwargs: Mock(get_tracer=Mock(return_value=tracer)),
    )

    telemetry = Telemetry()
    telemetry.flow_creation_span("ResearchFlow")

    tracer.start_span.assert_called_once_with("Flow Creation")
    span.set_attribute.assert_any_call("crewai_version", "1.0.0")
    span.set_attribute.assert_any_call("flow_name", "ResearchFlow")
    span.end.assert_called_once()
