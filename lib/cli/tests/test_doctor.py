from __future__ import annotations

from importlib.metadata import PackageNotFoundError
import json
from pathlib import Path
from unittest import mock

import pytest

from click.testing import CliRunner
from crewai_cli import doctor as doctor_module
from crewai_cli.cli import crewai, doctor as doctor_command


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def doctor_env(monkeypatch, tmp_path, no_provider_keys):
    for name in ("MODEL", "MODEL_NAME", "OPENAI_MODEL_NAME"):
        monkeypatch.delenv(name, raising=False)
    settings_path = tmp_path / "config" / "settings.json"
    storage_path = tmp_path / "storage"
    monkeypatch.setattr(doctor_module, "get_writable_config_path", lambda: settings_path)
    monkeypatch.setattr(doctor_module, "db_storage_dir", lambda: storage_path)
    monkeypatch.setattr(
        doctor_module, "_env_file", lambda project_dir: project_dir / ".env"
    )
    monkeypatch.setattr(
        doctor_module,
        "package_version",
        lambda name: {"crewai": "1.15.54", "crewai-cli": "1.15.54"}[name],
    )
    return tmp_path


def _make_project(root, extra=""):
    (root / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n\n'
        '[tool.crewai]\ntype = "crew"\n' + extra,
        encoding="utf-8",
    )
    return root


def _checks_by_name(result):
    payload = json.loads(result.output)
    return payload, {check["name"]: check for check in payload["checks"]}


@pytest.mark.parametrize(
    ("version_info", "expected"),
    [((3, 10), "pass"), ((3, 13), "pass"), ((3, 9), "fail"), ((3, 14), "fail")],
)
def test_check_python_supported_range(version_info, expected):
    assert doctor_module._check_python(version_info).status == expected


def test_doctor_json_for_healthy_project(doctor_env, monkeypatch, runner):
    project = _make_project(doctor_env)
    (project / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
    monkeypatch.chdir(project)

    result = runner.invoke(crewai, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    payload, checks = _checks_by_name(result)
    assert payload["ok"] is True
    assert list(checks) == [
        "python",
        "crewai",
        "cli-config",
        "project",
        "credentials",
        "storage",
    ]
    assert all(check["status"] == "pass" for check in checks.values())
    assert "demo" in checks["project"]["message"]
    assert "OPENAI_API_KEY" not in json.dumps(payload)


def test_doctor_reports_missing_api_key(doctor_env, monkeypatch, runner):
    project = _make_project(doctor_env)
    monkeypatch.chdir(project)

    result = runner.invoke(doctor_command, ["--json"])

    assert result.exit_code == 1, result.output
    payload, checks = _checks_by_name(result)
    assert payload["ok"] is False
    credentials = checks["credentials"]
    assert credentials["status"] == "fail"
    assert "OPENAI_API_KEY" in credentials["message"]
    assert "OPENAI_API_KEY" in credentials["hint"]
    assert ".env" in credentials["hint"]
    assert checks["project"]["status"] == "pass"

    text = runner.invoke(doctor_command)
    assert text.exit_code == 1
    assert "FAIL" in text.output
    assert "credentials" in text.output
    assert "missing API key(s)" in text.output
    assert "1 failed" in text.output


def test_doctor_json_crew_checks_definition_models(doctor_env, monkeypatch, runner):
    project = _make_project(doctor_env, 'definition = "crew.jsonc"\n')
    (project / "crew.jsonc").write_text(
        json.dumps({"llm": "anthropic/claude-sonnet-4-5"}), encoding="utf-8"
    )
    monkeypatch.chdir(project)

    missing = runner.invoke(doctor_command, ["--json"])
    assert missing.exit_code == 1, missing.output
    _, checks = _checks_by_name(missing)
    assert checks["project"]["status"] == "pass"
    assert "crew.jsonc" in checks["project"]["message"]
    assert checks["credentials"]["status"] == "fail"
    assert "ANTHROPIC_API_KEY" in checks["credentials"]["message"]

    (project / ".env").write_text("ANTHROPIC_API_KEY=sk-ant\n", encoding="utf-8")
    present = runner.invoke(doctor_command, ["--json"])
    assert present.exit_code == 0, present.output
    _, checks = _checks_by_name(present)
    assert checks["credentials"]["status"] == "pass"


def test_doctor_warns_outside_project(doctor_env, monkeypatch, runner):
    monkeypatch.chdir(doctor_env)

    result = runner.invoke(doctor_command, ["--json"])

    assert result.exit_code == 0, result.output
    payload, checks = _checks_by_name(result)
    assert payload["ok"] is True
    assert checks["project"]["status"] == "warn"
    assert "no pyproject.toml" in checks["project"]["message"]
    assert checks["credentials"]["status"] == "warn"
    assert "skipped" in checks["credentials"]["message"]


def test_doctor_warns_without_crewai_table(doctor_env, monkeypatch, runner):
    (doctor_env / "pyproject.toml").write_text(
        '[project]\nname = "plain"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    monkeypatch.chdir(doctor_env)

    result = runner.invoke(doctor_command, ["--json"])

    assert result.exit_code == 0, result.output
    _, checks = _checks_by_name(result)
    assert checks["project"]["status"] == "warn"
    assert "[tool.crewai]" in checks["project"]["message"]
    assert "skipped" in checks["credentials"]["message"]


def test_doctor_fails_on_invalid_definition(doctor_env, monkeypatch, runner):
    project = _make_project(doctor_env, 'definition = "../outside.json"\n')
    monkeypatch.chdir(project)

    result = runner.invoke(doctor_command, ["--json"])

    assert result.exit_code == 1, result.output
    payload, checks = _checks_by_name(result)
    assert payload["ok"] is False
    assert checks["project"]["status"] == "fail"
    assert "definition" in checks["project"]["message"]
    assert checks["credentials"]["status"] == "warn"
    assert "skipped" in checks["credentials"]["message"]


def test_doctor_warns_on_invalid_settings_json(doctor_env, monkeypatch, runner):
    project = _make_project(doctor_env)
    (project / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
    settings_path = doctor_env / "config" / "settings.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text("{not json", encoding="utf-8")
    monkeypatch.chdir(project)

    result = runner.invoke(doctor_command, ["--json"])

    assert result.exit_code == 0, result.output
    _, checks = _checks_by_name(result)
    assert checks["cli-config"]["status"] == "warn"
    assert "not valid JSON" in checks["cli-config"]["message"]


def test_doctor_fails_when_crewai_missing(doctor_env, monkeypatch, runner):
    project = _make_project(doctor_env)
    (project / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")

    def version(name):
        if name == "crewai":
            raise PackageNotFoundError(name)
        return "1.15.54"

    monkeypatch.setattr(doctor_module, "package_version", version)
    monkeypatch.chdir(project)

    result = runner.invoke(doctor_command, ["--json"])

    assert result.exit_code == 1, result.output
    _, checks = _checks_by_name(result)
    assert checks["crewai"]["status"] == "fail"
    assert "not installed" in checks["crewai"]["message"]
    assert "pip install crewai" in checks["crewai"]["hint"]


def test_doctor_fails_when_storage_is_not_writable(doctor_env, monkeypatch, runner):
    project = _make_project(doctor_env)
    (project / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
    blocked = doctor_env / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(doctor_module, "db_storage_dir", lambda: blocked)
    monkeypatch.chdir(project)

    result = runner.invoke(doctor_command, ["--json"])

    assert result.exit_code == 1, result.output
    payload, checks = _checks_by_name(result)
    assert payload["ok"] is False
    assert checks["storage"]["status"] == "fail"
    assert str(blocked) in checks["storage"]["message"]


def test_doctor_config_path_unavailable(doctor_env, monkeypatch, runner):
    project = _make_project(doctor_env)
    (project / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
    monkeypatch.setattr(doctor_module, "get_writable_config_path", lambda: None)
    monkeypatch.chdir(project)

    result = runner.invoke(doctor_command, ["--json"])

    assert result.exit_code == 1, result.output
    _, checks = _checks_by_name(result)
    assert checks["cli-config"]["status"] == "fail"


def test_doctor_help_documents_command(runner):
    result = runner.invoke(crewai, ["doctor", "--help"])

    assert result.exit_code == 0, result.output
    assert "Check the local environment" in result.output
    assert "--json" in result.output


def test_run_doctor_returns_exit_code(doctor_env, monkeypatch, capsys):
    project = _make_project(doctor_env)
    (project / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")

    assert doctor_module.run_doctor(project, as_json=True) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_installed_version_handles_missing_package(monkeypatch):
    with mock.patch.object(
        doctor_module, "package_version", side_effect=PackageNotFoundError("x")
    ):
        assert doctor_module._installed_version("missing") is None
