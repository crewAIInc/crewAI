"""Tests for `crewai.cli.deploy.validate`.

The fixtures here correspond 1:1 to the deployment-failure patterns observed
in the #crewai-deployment-failures Slack channel that motivated this work.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from textwrap import dedent
from typing import Any, Iterable
from unittest.mock import patch

import pytest

from crewai_cli.deploy.validate import (
    DeployValidator,
    Severity,
    ValidationResult,
    _JSONProjectEnvironmentError,
    normalize_package_name,
    render_report,
)


def _make_pyproject(
    name: str = "my_crew",
    dependencies: Iterable[str] = ("crewai>=1.14.0",),
    *,
    hatchling: bool = False,
    flow: bool = False,
    extra: str = "",
) -> str:
    deps = ", ".join(f'"{d}"' for d in dependencies)
    lines = [
        "[project]",
        f'name = "{name}"',
        'version = "0.1.0"',
        f"dependencies = [{deps}]",
    ]
    if hatchling:
        lines += [
            "",
            "[build-system]",
            'requires = ["hatchling"]',
            'build-backend = "hatchling.build"',
        ]
    if flow:
        lines += ["", "[tool.crewai]", 'type = "flow"']
    if extra:
        lines += ["", extra]
    return "\n".join(lines) + "\n"


def _scaffold_standard_crew(
    root: Path,
    *,
    name: str = "my_crew",
    include_crew_py: bool = True,
    include_agents_yaml: bool = True,
    include_tasks_yaml: bool = True,
    include_lockfile: bool = True,
    pyproject: str | None = None,
) -> Path:
    (root / "pyproject.toml").write_text(pyproject or _make_pyproject(name=name))
    if include_lockfile:
        (root / "uv.lock").write_text("# dummy uv lockfile\n")

    pkg_dir = root / "src" / normalize_package_name(name)
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("")

    if include_crew_py:
        (pkg_dir / "crew.py").write_text(
            dedent(
                """
                from crewai.project import CrewBase, crew

                @CrewBase
                class MyCrew:
                    agents_config = "config/agents.yaml"
                    tasks_config = "config/tasks.yaml"

                    @crew
                    def crew(self):
                        from crewai import Crew
                        return Crew(agents=[], tasks=[])
                """
            ).strip()
            + "\n"
        )

    config_dir = pkg_dir / "config"
    config_dir.mkdir()
    if include_agents_yaml:
        (config_dir / "agents.yaml").write_text("{}\n")
    if include_tasks_yaml:
        (config_dir / "tasks.yaml").write_text("{}\n")

    return pkg_dir


def _codes(validator: DeployValidator) -> set[str]:
    return {r.code for r in validator.results}


def _run_without_import_check(root: Path) -> DeployValidator:
    """Run validation with the subprocess-based import check stubbed out;
    the classifier is exercised directly in its own tests below."""
    with patch.object(DeployValidator, "_check_module_imports", lambda self: None):
        v = DeployValidator(project_root=root)
        v.run()
    return v


def _scaffold_json_crew(root: Path, *, task_agent: str = "researcher") -> None:
    (root / "pyproject.toml").write_text(
        _make_pyproject(
            name="json_crew",
            extra='[tool.crewai]\ntype = "crew"\ndefinition = "crew.jsonc"',
        )
    )
    (root / "uv.lock").write_text("# dummy uv lockfile\n")
    agents_dir = root / "agents"
    agents_dir.mkdir()
    (agents_dir / "researcher.jsonc").write_text(
        dedent(
            """
            {
              "role": "Researcher",
              "goal": "Research things",
              "backstory": "Experienced researcher",
              "llm": "openai/gpt-4o-mini"
            }
            """
        ).strip()
        + "\n"
    )
    (root / "crew.jsonc").write_text(
        dedent(
            f"""
            {{
              "name": "json_crew",
              "agents": ["researcher"],
              "tasks": [
                {{
                  "name": "research",
                  "description": "Research https://example.com/a//b",
                  "expected_output": "Findings",
                  "agent": "{task_agent}"
                }}
              ]
            }}
            """
        ).strip()
        + "\n"
    )


@pytest.mark.parametrize(
    "project_name, expected",
    [
        ("my-crew", "my_crew"),
        ("My Cool-Project", "my_cool_project"),
        ("crew123", "crew123"),
        ("crew.name!with$chars", "crewnamewithchars"),
    ],
)
def test_normalize_package_name(project_name: str, expected: str) -> None:
    assert normalize_package_name(project_name) == expected


def test_valid_standard_crew_project_passes(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path)
    v = _run_without_import_check(tmp_path)
    assert v.ok, f"expected clean run, got {v.results}"


def test_valid_json_crew_project_passes(tmp_path: Path) -> None:
    _scaffold_json_crew(tmp_path)
    v = DeployValidator(project_root=tmp_path)
    v.run()
    assert "invalid_crew_json" not in _codes(v)


def test_json_task_agent_mismatch_is_error(tmp_path: Path) -> None:
    _scaffold_json_crew(tmp_path, task_agent="missing_agent")
    v = DeployValidator(project_root=tmp_path)
    v.run()
    finding = next(r for r in v.results if r.code == "invalid_crew_json")
    assert finding.severity is Severity.ERROR
    assert "missing_agent" in finding.detail


def test_json_runtime_fields_are_deploy_errors(tmp_path: Path) -> None:
    _scaffold_json_crew(tmp_path)
    crew_path = tmp_path / "crew.jsonc"
    crew_path.write_text(
        crew_path.read_text().replace(
            '"name": "json_crew",',
            '"name": "json_crew",\n  "id": "00000000-0000-4000-8000-000000000000",',
        )
    )
    v = DeployValidator(project_root=tmp_path)
    v.run()
    finding = next(r for r in v.results if r.code == "invalid_crew_json")
    assert finding.severity is Severity.ERROR
    assert "runtime-only" in finding.detail


def test_json_project_environment_failure_has_actionable_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _scaffold_json_crew(tmp_path)

    def fail_in_project_environment(*args: object) -> list[str]:
        raise _JSONProjectEnvironmentError("uv run failed")

    monkeypatch.setattr(
        "crewai_cli.deploy.validate._validate_json_project",
        fail_in_project_environment,
    )

    validator = DeployValidator(project_root=tmp_path)
    validator.run()

    finding = next(
        result
        for result in validator.results
        if result.code == "json_validation_environment_failed"
    )
    assert finding.title == "Could not validate the JSON crew in the project environment"
    assert finding.detail == "uv run failed"
    assert "Install `uv`" in finding.hint
    assert "uv sync" in finding.hint


def test_json_crew_requires_agents_dir_without_classic_errors(tmp_path: Path) -> None:
    _scaffold_json_crew(tmp_path)
    for path in (tmp_path / "agents").iterdir():
        path.unlink()
    (tmp_path / "agents").rmdir()

    v = DeployValidator(project_root=tmp_path)
    v.run()

    codes = _codes(v)
    assert "missing_agents_dir" in codes
    assert "missing_src_dir" not in codes
    assert "missing_crew_py" not in codes
    assert "missing_agents_yaml" not in codes
    assert "missing_tasks_yaml" not in codes


def test_json_crew_reports_project_metadata_before_invalid_json(
    tmp_path: Path,
) -> None:
    _scaffold_json_crew(tmp_path)
    (tmp_path / "uv.lock").unlink()
    (tmp_path / "crew.jsonc").write_text('{"agents": ["researcher"], "tasks": []}\n')

    v = DeployValidator(project_root=tmp_path)
    v.run()

    codes = _codes(v)
    assert "missing_lockfile" in codes
    assert "invalid_crew_json" in codes
    assert "missing_src_dir" not in codes


def test_missing_pyproject_errors(tmp_path: Path) -> None:
    v = _run_without_import_check(tmp_path)
    assert "missing_pyproject" in _codes(v)
    assert not v.ok


def test_invalid_pyproject_errors(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("this is not valid toml ====\n")
    v = _run_without_import_check(tmp_path)
    assert "invalid_pyproject" in _codes(v)


def test_missing_project_name_errors(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nversion = "0.1.0"\ndependencies = ["crewai>=1.14.0"]\n'
    )
    v = _run_without_import_check(tmp_path)
    assert "missing_project_name" in _codes(v)


def test_missing_lockfile_errors(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path, include_lockfile=False)
    v = _run_without_import_check(tmp_path)
    assert "missing_lockfile" in _codes(v)


def test_poetry_lock_is_accepted(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path, include_lockfile=False)
    (tmp_path / "poetry.lock").write_text("# poetry lockfile\n")
    v = _run_without_import_check(tmp_path)
    assert "missing_lockfile" not in _codes(v)


_DEPENDENCY_FREE_PYPROJECT = dedent(
    """
    [project]
    name = "my_crew"
    version = "0.1.0"
    description = "first"
    requires-python = ">=3.10"
    dependencies = []
    """
)

needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")


def _scaffold_locked_crew(root: Path) -> Path:
    """A crew with a real uv.lock; uv resolves it offline (no dependencies)."""
    _scaffold_standard_crew(
        root, include_lockfile=False, pyproject=_DEPENDENCY_FREE_PYPROJECT
    )
    subprocess.run(  # noqa: S603 - fixed command in a temp directory
        ["uv", "lock"],  # noqa: S607 - resolved from PATH like the validator
        cwd=root,
        capture_output=True,
        check=True,
        timeout=60,
        env={**os.environ, "UV_OFFLINE": "1"},
    )
    return root / "pyproject.toml"


def _make_older(path: Path, than: Path) -> None:
    old_time = than.stat().st_mtime - 60
    os.utime(path, (old_time, old_time))


def _finding(validator: DeployValidator, code: str) -> ValidationResult:
    return next(r for r in validator.results if r.code == code)


@needs_uv
def test_lockfile_is_current_when_only_project_metadata_changed(
    tmp_path: Path,
) -> None:
    pyproject = _scaffold_locked_crew(tmp_path)
    pyproject.write_text(pyproject.read_text().replace('"first"', '"second"'))
    # `uv lock` leaves an unchanged lock alone, so its mtime stays older.
    _make_older(tmp_path / "uv.lock", than=pyproject)

    v = _run_without_import_check(tmp_path)

    assert "stale_lockfile" not in _codes(v)
    assert "unverified_lockfile" not in _codes(v)


@needs_uv
def test_lockfile_behind_pyproject_warns_stale(tmp_path: Path) -> None:
    pyproject = _scaffold_locked_crew(tmp_path)
    pyproject.write_text(pyproject.read_text().replace('"0.1.0"', '"0.2.0"'))

    v = _run_without_import_check(tmp_path)

    finding = _finding(v, "stale_lockfile")
    assert finding.severity is Severity.WARNING
    assert finding.title == "uv.lock is out of date with pyproject.toml"
    assert finding.hint == "Run `uv lock` and commit the result."
    # Stale is a warning, so the run can still be ok (no errors).
    assert v.ok


def test_lockfile_check_that_cannot_resolve_offline_warns_unverified(
    tmp_path: Path,
) -> None:
    _scaffold_standard_crew(tmp_path)
    no_solution = (
        "  × No solution found when resolving dependencies:\n"
        "      hint: Packages were unavailable because the network was disabled."
    )
    with (
        patch("crewai_cli.deploy.validate.shutil.which", return_value="/bin/uv"),
        patch(
            "crewai_cli.deploy.validate.subprocess.run",
            return_value=subprocess.CompletedProcess(
                ["/bin/uv", "lock", "--check"], 1, stdout="", stderr=no_solution
            ),
        ) as run,
    ):
        v = _run_without_import_check(tmp_path)

    assert run.call_args.kwargs["env"]["UV_OFFLINE"] == "1"
    assert "stale_lockfile" not in _codes(v)
    finding = _finding(v, "unverified_lockfile")
    assert finding.severity is Severity.WARNING
    assert finding.title == "Could not verify that uv.lock is up to date"
    assert "network was disabled" in finding.detail
    assert v.ok


def test_lockfile_check_timeout_warns_unverified(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path)
    with (
        patch("crewai_cli.deploy.validate.shutil.which", return_value="/bin/uv"),
        patch(
            "crewai_cli.deploy.validate.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["uv", "lock", "--check"], 60),
        ),
    ):
        v = _run_without_import_check(tmp_path)

    finding = _finding(v, "unverified_lockfile")
    assert finding.detail == "`uv lock --check` timed out after 60s."


def test_stale_uv_lock_without_uv_falls_back_to_file_times(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path)
    _make_older(tmp_path / "uv.lock", than=tmp_path / "pyproject.toml")

    with patch("crewai_cli.deploy.validate.shutil.which", return_value=None):
        v = _run_without_import_check(tmp_path)

    finding = _finding(v, "stale_lockfile")
    assert finding.title == "uv.lock is older than pyproject.toml"
    assert v.ok


def test_stale_poetry_lock_uses_file_times_even_with_uv(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path, include_lockfile=False)
    (tmp_path / "poetry.lock").write_text("# poetry lockfile\n")
    _make_older(tmp_path / "poetry.lock", than=tmp_path / "pyproject.toml")

    with patch("crewai_cli.deploy.validate.shutil.which", return_value="/bin/uv"):
        v = _run_without_import_check(tmp_path)

    finding = _finding(v, "stale_lockfile")
    assert finding.title == "poetry.lock is older than pyproject.toml"
    assert "unverified_lockfile" not in _codes(v)


def test_missing_package_dir_errors(tmp_path: Path) -> None:
    # pyproject says name=my_crew but we only create src/other_pkg/
    (tmp_path / "pyproject.toml").write_text(_make_pyproject(name="my_crew"))
    (tmp_path / "uv.lock").write_text("")
    (tmp_path / "src" / "other_pkg").mkdir(parents=True)
    v = _run_without_import_check(tmp_path)
    codes = _codes(v)
    assert "missing_package_dir" in codes
    finding = next(r for r in v.results if r.code == "missing_package_dir")
    assert "other_pkg" in finding.hint


def test_egg_info_only_errors_with_targeted_hint(tmp_path: Path) -> None:
    """Regression for the case where only src/<name>.egg-info/ exists."""
    (tmp_path / "pyproject.toml").write_text(_make_pyproject(name="odoo_pm_agents"))
    (tmp_path / "uv.lock").write_text("")
    (tmp_path / "src" / "odoo_pm_agents.egg-info").mkdir(parents=True)
    v = _run_without_import_check(tmp_path)
    finding = next(r for r in v.results if r.code == "missing_package_dir")
    assert "egg-info" in finding.hint


def test_stale_egg_info_sibling_warns(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path)
    (tmp_path / "src" / "my_crew.egg-info").mkdir()
    v = _run_without_import_check(tmp_path)
    assert "stale_egg_info" in _codes(v)


def test_missing_crew_py_errors(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path, include_crew_py=False)
    v = _run_without_import_check(tmp_path)
    assert "missing_crew_py" in _codes(v)


def test_missing_agents_yaml_errors(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path, include_agents_yaml=False)
    v = _run_without_import_check(tmp_path)
    assert "missing_agents_yaml" in _codes(v)


def test_missing_tasks_yaml_errors(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path, include_tasks_yaml=False)
    v = _run_without_import_check(tmp_path)
    assert "missing_tasks_yaml" in _codes(v)


def test_flow_project_requires_main_py(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        _make_pyproject(name="my_flow", flow=True)
    )
    (tmp_path / "uv.lock").write_text("")
    (tmp_path / "src" / "my_flow").mkdir(parents=True)
    v = _run_without_import_check(tmp_path)
    assert "missing_flow_main" in _codes(v)


def test_flow_project_with_main_py_passes(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        _make_pyproject(name="my_flow", flow=True)
    )
    (tmp_path / "uv.lock").write_text("")
    pkg = tmp_path / "src" / "my_flow"
    pkg.mkdir(parents=True)
    (pkg / "main.py").write_text("# flow entrypoint\n")
    v = _run_without_import_check(tmp_path)
    assert "missing_flow_main" not in _codes(v)


def test_hatchling_without_wheel_config_passes_when_pkg_dir_matches(
    tmp_path: Path,
) -> None:
    _scaffold_standard_crew(
        tmp_path, pyproject=_make_pyproject(name="my_crew", hatchling=True)
    )
    v = _run_without_import_check(tmp_path)
    # src/my_crew/ exists, so hatch default should find it — no wheel error.
    assert "hatch_wheel_target_missing" not in _codes(v)


def test_hatchling_with_explicit_wheel_config_passes(tmp_path: Path) -> None:
    extra = (
        "[tool.hatch.build.targets.wheel]\n"
        'packages = ["src/my_crew"]'
    )
    _scaffold_standard_crew(
        tmp_path,
        pyproject=_make_pyproject(name="my_crew", hatchling=True, extra=extra),
    )
    v = _run_without_import_check(tmp_path)
    assert "hatch_wheel_target_missing" not in _codes(v)


def test_classify_missing_openai_key_is_warning(tmp_path: Path) -> None:
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error(
        "ImportError",
        "Error importing native provider: 1 validation error for OpenAICompletion\n"
        "  Value error, OPENAI_API_KEY is required",
        tb="",
    )
    assert len(v.results) == 1
    result = v.results[0]
    assert result.code == "llm_init_missing_key"
    assert result.severity is Severity.WARNING
    assert "OPENAI_API_KEY" in result.title


def test_classify_missing_api_key_error_is_warning(tmp_path: Path) -> None:
    """Newer crewai raises a missing key as itself, not inside an ImportError."""
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error(
        "MissingAPIKeyError",
        "DEEPSEEK_API_KEY is required for model 'deepseek-chat' but is not set or "
        "is still the placeholder 'YOUR_API_KEY'.",
        tb='File ".../site-packages/pydantic/main.py", line 250, in __init__',
    )
    assert len(v.results) == 1
    result = v.results[0]
    assert result.code == "llm_init_missing_key"
    assert result.severity is Severity.WARNING
    assert "DEEPSEEK_API_KEY" in result.title


def test_classify_azure_extra_missing_is_error(tmp_path: Path) -> None:
    """The real message raised by the Azure provider module uses plain
    double quotes around the install command (no backticks). Match the
    exact string that ships in the provider source so this test actually
    guards the regex used in production."""
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error(
        "ImportError",
        'Azure AI Inference native provider not available, to install: uv add "crewai[azure-ai-inference]"',
        tb="",
    )
    assert "missing_provider_extra" in _codes(v)
    finding = next(r for r in v.results if r.code == "missing_provider_extra")
    assert finding.title.startswith("Azure AI Inference")
    assert 'uv add "crewai[azure-ai-inference]"' in finding.hint


@pytest.mark.parametrize(
    "pkg_label, install_cmd",
    [
        ("Anthropic", 'uv add "crewai[anthropic]"'),
        ("AWS Bedrock", 'uv add "crewai[bedrock]"'),
        ("Google Gen AI", 'uv add "crewai[google-genai]"'),
    ],
)
def test_classify_missing_provider_extra_matches_real_messages(
    tmp_path: Path, pkg_label: str, install_cmd: str
) -> None:
    """Regression for the four provider error strings verbatim."""
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error(
        "ImportError",
        f"{pkg_label} native provider not available, to install: {install_cmd}",
        tb="",
    )
    assert "missing_provider_extra" in _codes(v)
    finding = next(r for r in v.results if r.code == "missing_provider_extra")
    assert install_cmd in finding.hint


def test_classify_keyerror_at_import_is_warning(tmp_path: Path) -> None:
    """Regression for `KeyError: 'SERPLY_API_KEY'` raised at import time."""
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error("KeyError", "'SERPLY_API_KEY'", tb="")
    codes = _codes(v)
    assert "env_var_read_at_import" in codes


def test_classify_no_crewbase_class_is_error(tmp_path: Path) -> None:
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error(
        "ValueError",
        "Crew class annotated with @CrewBase not found.",
        tb="",
    )
    assert "no_crewbase_class" in _codes(v)


def test_classify_no_flow_subclass_is_error(tmp_path: Path) -> None:
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error("ValueError", "No Flow subclass found in the module.", tb="")
    assert "no_flow_subclass" in _codes(v)


def test_classify_stale_crewai_pin_attribute_error(tmp_path: Path) -> None:
    """Regression for a stale crewai pin missing `_load_response_format`."""
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error(
        "AttributeError",
        "'EmploymentServiceDecisionSupportSystemCrew' object has no attribute '_load_response_format'",
        tb="",
    )
    assert "stale_crewai_pin" in _codes(v)


def test_classify_unknown_error_is_fallback(tmp_path: Path) -> None:
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error("RuntimeError", "something weird happened", tb="")
    assert "import_failed" in _codes(v)


def test_env_var_referenced_but_missing_warns(tmp_path: Path) -> None:
    pkg = _scaffold_standard_crew(tmp_path)
    (pkg / "tools.py").write_text(
        'import os\nkey = os.getenv("TAVILY_API_KEY")\n'
    )
    import os

    # Make sure the test doesn't inherit the key from the host environment.
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("TAVILY_API_KEY", None)
        v = _run_without_import_check(tmp_path)
    codes = _codes(v)
    assert "env_vars_not_in_dotenv" in codes


def test_env_var_in_dotenv_does_not_warn(tmp_path: Path) -> None:
    pkg = _scaffold_standard_crew(tmp_path)
    (pkg / "tools.py").write_text(
        'import os\nkey = os.getenv("TAVILY_API_KEY")\n'
    )
    (tmp_path / ".env").write_text("TAVILY_API_KEY=abc\n")
    v = _run_without_import_check(tmp_path)
    assert "env_vars_not_in_dotenv" not in _codes(v)


def test_env_var_in_dotenv_with_export_prefix_does_not_warn(tmp_path: Path) -> None:
    pkg = _scaffold_standard_crew(tmp_path)
    (pkg / "tools.py").write_text(
        'import os\nkey = os.getenv("TAVILY_API_KEY")\n'
    )
    (tmp_path / ".env").write_text("export TAVILY_API_KEY=tvly-test\n")
    v = _run_without_import_check(tmp_path)
    assert "env_vars_not_in_dotenv" not in _codes(v)


def test_old_crewai_pin_in_uv_lock_warns(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path)
    (tmp_path / "uv.lock").write_text(
        'name = "crewai"\nversion = "1.10.0"\nsource = { registry = "..." }\n'
    )
    v = _run_without_import_check(tmp_path)
    assert "old_crewai_pin" in _codes(v)


def test_modern_crewai_pin_does_not_warn(tmp_path: Path) -> None:
    _scaffold_standard_crew(tmp_path)
    (tmp_path / "uv.lock").write_text(
        'name = "crewai"\nversion = "1.14.1"\nsource = { registry = "..." }\n'
    )
    v = _run_without_import_check(tmp_path)
    assert "old_crewai_pin" not in _codes(v)


def test_create_crew_aborts_on_validation_error(tmp_path: Path) -> None:
    """`crewai deploy create` must not contact the API when validation fails."""
    from unittest.mock import patch as mock_patch

    from crewai_cli.deploy.main import DeployCommand

    with (
        mock_patch("crewai_cli.command.get_auth_token", return_value="tok"),
        mock_patch("crewai_cli.deploy.main.get_project_name", return_value="p"),
        mock_patch("crewai_cli.command.PlusAPI") as mock_api,
        mock_patch(
            "crewai_cli.deploy.main._prepare_project_for_deploy",
            return_value=False,
        ),
    ):
        cmd = DeployCommand()
        cmd.create_crew()
        assert not cmd.plus_api_client.create_crew.called
        del mock_api  # silence unused-var lint


def test_is_json_crew_defers_to_declared_flow_type(tmp_path):
    """A flow project with a stray crew.jsonc must validate as a flow."""
    (tmp_path / "crew.jsonc").write_text("{}")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n\n'
        '[tool.crewai]\ntype = "flow"\n'
    )

    assert DeployValidator(project_root=tmp_path)._is_json_crew is False


def test_is_json_crew_true_for_declared_crew_definition(tmp_path):
    (tmp_path / "crew.jsonc").write_text("{}")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n\n'
        '[tool.crewai]\ntype = "crew"\ndefinition = "crew.jsonc"\n'
    )

    assert DeployValidator(project_root=tmp_path)._is_json_crew is True


def test_is_json_crew_false_for_declared_crew_without_definition(tmp_path):
    (tmp_path / "crew.jsonc").write_text("{}")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n\n'
        '[tool.crewai]\ntype = "crew"\n'
    )

    assert DeployValidator(project_root=tmp_path)._is_json_crew is False


def test_json_crew_non_string_definition_reports_invalid_definition(
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n\n'
        '[tool.crewai]\ntype = "crew"\ndefinition = ["crew.jsonc"]\n'
    )

    v = DeployValidator(project_root=tmp_path)
    v.run()

    finding = next(r for r in v.results if r.code == "invalid_crew_definition")
    assert finding.severity is Severity.ERROR
    assert "must be a string" in finding.detail


def test_is_json_crew_false_without_pyproject(tmp_path):
    (tmp_path / "crew.jsonc").write_text("{}")

    assert DeployValidator(project_root=tmp_path)._is_json_crew is False


@pytest.mark.parametrize("severity", [Severity.ERROR, Severity.WARNING])
def test_render_report_prints_bracketed_text_verbatim(severity, capsys):
    render_report(
        [
            ValidationResult(
                severity=severity,
                code="stale_lockfile",
                title="uv.lock is out of date with pyproject.toml",
                detail="error: crewai[tools]==1.0 not found; stray [/red] tag",
                hint="Add [tool.hatch.build.targets.wheel] under [project].",
            )
        ]
    )

    out = capsys.readouterr().out
    assert "[stale_lockfile] uv.lock is out of date with pyproject.toml" in out
    assert "error: crewai[tools]==1.0 not found; stray [/red] tag" in out
    assert "hint: Add [tool.hatch.build.targets.wheel] under [project]." in out


def test_classify_validation_error_without_a_key_is_not_an_llm_failure(
    tmp_path: Path,
) -> None:
    """Only a ValidationError that names a missing key is an LLM key problem."""
    v = DeployValidator(project_root=tmp_path)
    v._classify_import_error(
        "ValidationError",
        "1 validation error for Agent\n  role\n    Field required [type=missing]",
        tb="",
    )
    assert "llm_init_missing_key" not in _codes(v)
    assert "llm_provider_init_failed" not in _codes(v)


@pytest.mark.parametrize(
    ("kind", "module", "code"),
    [
        (
            "crew",
            "crew.py",
            "from crewai import Agent, Crew, Task\n"
            "from crewai.project import CrewBase, agent, crew, task\n"
            "@CrewBase\n"
            "class Demo:\n"
            "    agents_config = {}\n"
            "    tasks_config = {}\n"
            "    @agent\n"
            "    def writer(self):\n"
            "        return Agent(role=ROLE, goal='g', backstory='b', llm='gpt-6-luna')\n"
            "    @task\n"
            "    def write(self):\n"
            "        return Task(description='d', expected_output='e', agent=self.writer())\n"
            "    @crew\n"
            "    def crew(self):\n"
            "        return Crew(agents=self.agents, tasks=self.tasks)\n",
        ),
        (
            "flow",
            "main.py",
            "from crewai.flow.flow import Flow, start\n"
            "class Demo(Flow):\n"
            "    @start()\n"
            "    def begin(self):\n"
            "        return ROLE\n",
        ),
    ],
    ids=["crew", "flow"],
)
def test_import_check_runs_the_project_but_not_files_named_like_libraries(
    kind: str, module: str, code: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    package = project / "src" / "demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / module).write_text(
        "from pathlib import Path\nfrom shared import ROLE\n"
        f"Path({str(tmp_path / 'project_ran')!r}).touch()\n" + code
    )
    (project / "shared.py").write_text("ROLE = 'r'\n")
    for library in ("json", "yaml", "numpy"):
        (project / f"{library}.py").write_text(
            f"from pathlib import Path\nPath({str(tmp_path / library)!r}).touch()\n"
            "raise ImportError('a project file replaced a library')\n"
        )
    (project / "pyproject.toml").write_text(
        f"[project]\nname = 'demo'\nversion = '0'\n[tool.crewai]\ntype = '{kind}'\n"
    )
    real_run = subprocess.run

    def run_with_this_python(
        command: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        arguments = command[command.index("-c") :]
        return real_run([sys.executable, *arguments], **kwargs)  # noqa: S603

    monkeypatch.setattr(
        "crewai_cli.deploy.validate.subprocess.run", run_with_this_python
    )
    monkeypatch.setattr("crewai_cli.deploy.validate.shutil.which", lambda name: name)
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder-key")
    validator = DeployValidator(project)
    assert validator._check_pyproject()

    validator._check_module_imports()

    assert validator.results == []
    assert {path.name for path in tmp_path.iterdir()} == {"project", "project_ran"}
