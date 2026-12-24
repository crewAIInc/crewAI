"""Preflight checks for a local crewAI installation and project.

``crewai doctor`` reports what can stop ``crewai run``: the Python version, the
installed crewai package, the CLI settings file, the project's
``[tool.crewai]`` table, the API keys its configured models need, and the
storage directory.

Depends only on the standard library, click, python-dotenv and crewai-core, so
the checks run before a project's own environment is installed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Literal

import click
from crewai_core.paths import db_storage_dir
from crewai_core.project import (
    ProjectDefinitionError,
    configured_project_definition,
    get_crewai_project_config,
    read_toml,
)
from dotenv import dotenv_values

from crewai_cli.api_keys import (
    _ALTERNATIVE_KEYS,
    _env_file,
    _is_set,
    _json_crew_models,
    _python_models,
)
from crewai_cli.config import get_writable_config_path
from crewai_cli.constants import provider_for_model, required_key_names


CheckStatus = Literal["pass", "warn", "fail"]

_MIN_PYTHON: tuple[int, int] = (3, 10)
_MAX_PYTHON_EXCLUSIVE: tuple[int, int] = (3, 14)


@dataclass(frozen=True)
class Check:
    """One preflight check and what it found."""

    name: str
    status: CheckStatus
    message: str
    hint: str | None = None


@dataclass(frozen=True)
class _ProjectState:
    check: Check
    json_crew: Path | None = None
    check_credentials: bool = False
    credentials_skip: str = "skipped: no usable crewAI project in this directory"


def _installed_version(name: str) -> str | None:
    try:
        return package_version(name)
    except PackageNotFoundError:
        return None


def _check_python(version_info: tuple[int, int] | None = None) -> Check:
    current = (
        (sys.version_info.major, sys.version_info.minor)
        if version_info is None
        else version_info
    )
    supported = (
        f">={_MIN_PYTHON[0]}.{_MIN_PYTHON[1]},"
        f"<{_MAX_PYTHON_EXCLUSIVE[0]}.{_MAX_PYTHON_EXCLUSIVE[1]}"
    )
    label = f"Python {current[0]}.{current[1]}"
    if _MIN_PYTHON <= current < _MAX_PYTHON_EXCLUSIVE:
        return Check("python", "pass", f"{label} (supported: {supported})")
    return Check(
        "python",
        "fail",
        f"{label} is not supported (need {supported})",
        hint="run crewai with a supported Python interpreter (3.10 to 3.13)",
    )


def _check_crewai() -> Check:
    crewai_version = _installed_version("crewai")
    if crewai_version is None:
        return Check(
            "crewai",
            "fail",
            "crewai package is not installed",
            hint="install it with `pip install crewai` or `uv add crewai`",
        )
    cli_version = _installed_version("crewai-cli")
    detail = f"crewai {crewai_version}"
    if cli_version is not None:
        detail += f" (crewai-cli {cli_version})"
    return Check("crewai", "pass", detail)


def _check_cli_config() -> Check:
    path = get_writable_config_path()
    if path is None:
        return Check(
            "cli-config",
            "fail",
            "no writable location for crewai settings.json",
            hint="make your config directory, temp directory, or working directory writable",
        )
    if path.is_file():
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return Check(
                "cli-config",
                "warn",
                f"{path} is not valid JSON: {exc}",
                hint=f"fix or remove {path}; crewai ignores it until then",
            )
        return Check("cli-config", "pass", str(path))
    return Check("cli-config", "pass", f"{path} (not created yet)")


def _directory_writable(path: Path) -> bool:
    target = path
    while not target.exists():
        parent = target.parent
        if parent == target:
            return False
        target = parent
    if not target.is_dir():
        return False
    try:
        with tempfile.TemporaryFile(dir=target):
            pass
    except OSError:
        return False
    return True


def _check_project(project_dir: Path) -> _ProjectState:
    pyproject = project_dir / "pyproject.toml"
    if not pyproject.is_file():
        return _ProjectState(
            Check(
                "project",
                "warn",
                f"not inside a crewAI project (no pyproject.toml in {project_dir})",
                hint="run `crewai doctor` from a project created with `crewai create`",
            )
        )
    try:
        data = read_toml(pyproject)
    except (OSError, ValueError) as exc:
        return _ProjectState(
            Check(
                "project",
                "fail",
                f"could not read {pyproject}: {exc}",
                hint="fix pyproject.toml",
            )
        )
    config = get_crewai_project_config(data)
    if not config:
        return _ProjectState(
            Check(
                "project",
                "warn",
                "pyproject.toml has no [tool.crewai] table",
                hint="run `crewai doctor` from a crewAI project",
            )
        )
    project_type = config.get("type")
    type_label = project_type if isinstance(project_type, str) else "unknown"
    project_table = data.get("project")
    name = project_table.get("name") if isinstance(project_table, dict) else None
    label = f"{type_label} project"
    if isinstance(name, str) and name:
        label += f' "{name}"'
    definition: Path | None = None
    if "definition" in config:
        if not isinstance(project_type, str):
            return _ProjectState(
                Check(
                    "project",
                    "warn",
                    f"{label}: [tool.crewai].definition is set but type is missing",
                    hint='set [tool.crewai].type = "crew", "flow" or "agent"',
                )
            )
        try:
            definition = configured_project_definition(
                project_type, pyproject_data=data, project_root=project_dir
            )
        except ProjectDefinitionError as exc:
            return _ProjectState(
                Check(
                    "project",
                    "fail",
                    f"{label}: {exc}",
                    hint="fix [tool.crewai].definition in pyproject.toml",
                )
            )
    if project_type not in ("crew", "flow"):
        return _ProjectState(
            Check("project", "pass", label),
            credentials_skip=(
                "skipped: automatic API key checks cover crew and flow projects, "
                f"not {type_label} projects"
            ),
        )
    if definition is not None:
        return _ProjectState(
            Check("project", "pass", f"{label} (definition: {definition})"),
            json_crew=definition if project_type == "crew" else None,
            check_credentials=True,
        )
    return _ProjectState(Check("project", "pass", label), check_credentials=True)


def _check_credentials(project_dir: Path, json_crew: Path | None) -> Check:
    env_file = _env_file(project_dir)
    if env_file.exists() and not env_file.is_file():
        return Check(
            "credentials",
            "warn",
            f"cannot inspect {env_file}: not a regular file",
        )
    try:
        saved: Mapping[str, str | None] = (
            dict(dotenv_values(env_file)) if env_file.exists() else {}
        )
    except (OSError, ValueError) as exc:
        return Check("credentials", "warn", f"could not read {env_file}: {exc}")
    env_file_wins = json_crew is not None
    models = (
        _json_crew_models(json_crew, saved)
        if json_crew is not None
        else _python_models(project_dir, saved)
    )
    if not models:
        return Check("credentials", "pass", "no models configured; nothing to check")
    missing: list[str] = []
    required = False
    for model in models:
        provider = provider_for_model(model)
        names = required_key_names(provider) if provider else []
        for name in names:
            required = True
            if name in missing:
                continue
            if not any(
                _is_set(key, saved, env_file_wins)
                for key in (name, *_ALTERNATIVE_KEYS.get(name, ()))
            ):
                missing.append(name)
    if missing:
        keys = ", ".join(missing)
        return Check(
            "credentials",
            "fail",
            f"missing API key(s) for configured models: {keys}",
            hint=f"add {keys} to {env_file} or export it/them in your environment",
        )
    if not required:
        return Check(
            "credentials",
            "pass",
            f"no API key needed for configured models: {', '.join(models)}",
        )
    return Check(
        "credentials",
        "pass",
        f"required API keys are set for: {', '.join(models)}",
    )


def _check_storage() -> Check:
    path = db_storage_dir()
    if _directory_writable(path):
        return Check("storage", "pass", str(path))
    return Check(
        "storage",
        "fail",
        f"{path} is not writable",
        hint="fix permissions on the user data directory or set CREWAI_STORAGE_DIR",
    )


def collect_checks(project_dir: Path) -> list[Check]:
    """Run every check for ``project_dir``, in display order."""
    project = _check_project(project_dir)
    checks = [
        _check_python(),
        _check_crewai(),
        _check_cli_config(),
        project.check,
    ]
    if project.check_credentials:
        checks.append(_check_credentials(project_dir, project.json_crew))
    else:
        checks.append(Check("credentials", "warn", project.credentials_skip))
    checks.append(_check_storage())
    return checks


def _render_checks(checks: list[Check]) -> str:
    lines: list[str] = []
    for check in checks:
        lines.append(f"{check.status.upper():<4}  {check.name:<12}  {check.message}")
        if check.hint:
            lines.append(f"      hint: {check.hint}")
    passed = sum(1 for check in checks if check.status == "pass")
    warnings = sum(1 for check in checks if check.status == "warn")
    failed = sum(1 for check in checks if check.status == "fail")
    lines.append("")
    lines.append(f"{passed} passed, {warnings} warning(s), {failed} failed")
    return "\n".join(lines)


def _json_payload(checks: list[Check]) -> dict[str, Any]:
    return {
        "ok": not any(check.status == "fail" for check in checks),
        "checks": [
            {
                "name": check.name,
                "status": check.status,
                "message": check.message,
                **({"hint": check.hint} if check.hint else {}),
            }
            for check in checks
        ],
    }


def run_doctor(project_dir: Path, *, as_json: bool = False) -> int:
    """Run every check, print the report, and return the process exit code."""
    checks = collect_checks(project_dir)
    if as_json:
        click.echo(json.dumps(_json_payload(checks), indent=2))
    else:
        click.echo(_render_checks(checks))
    return 1 if any(check.status == "fail" for check in checks) else 0
