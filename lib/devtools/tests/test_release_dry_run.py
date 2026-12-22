"""Tests for ``devtools release --dry-run`` success and failure messaging (#11017)."""

from pathlib import Path
import re
from types import SimpleNamespace

from click.testing import CliRunner
from crewai_devtools import cli
import pytest


def _stub_release_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Stub external git/gh/package lookups so ``release`` runs hermetically."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lib").mkdir(exist_ok=True)
    monkeypatch.setattr(cli, "check_gh_installed", lambda: None)
    monkeypatch.setattr(
        cli,
        "get_packages",
        lambda _lib_dir: [SimpleNamespace(name="crewai")],
    )
    monkeypatch.setattr(cli, "_update_all_versions", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_update_docs_and_create_pr", lambda *args, **kwargs: None)


def test_release_dry_run_success_reports_preview_completion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A successful dry run reports a completed dry run, not a completed release."""
    _stub_release_env(monkeypatch, tmp_path)
    monkeypatch.setattr(
        cli,
        "_generate_release_notes",
        lambda *args, **kwargs: ("## Notes", None, False),
    )

    result = CliRunner().invoke(
        cli.cli,
        [
            "release",
            "1.15.53",
            "--dry-run",
            "--skip-enterprise",
            "--skip-litellm-catalog-update",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Dry run for release 1.15.53 completed successfully." in result.output
    assert "Release 1.15.53 complete!" not in result.output


def test_release_dry_run_phase2_failure_preserves_dry_run_and_avoids_tag_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Phase 2 dry-run failure does not claim the bump PR merged or suggest devtools tag."""
    _stub_release_env(monkeypatch, tmp_path)

    def fail_notes(*_args: object, **_kwargs: object) -> tuple[str, object, bool]:
        raise RuntimeError("Missing OPENAI_API_KEY")

    monkeypatch.setattr(cli, "_generate_release_notes", fail_notes)

    result = CliRunner().invoke(
        cli.cli,
        [
            "release",
            "1.15.53",
            "--dry-run",
            "--skip-enterprise",
            "--skip-litellm-catalog-update",
        ],
    )

    assert result.exit_code == 1
    normalized = re.sub(r"[│\s]+", " ", result.output)
    assert "Phase 2 failed during the release dry run." in normalized
    assert "No version bump, tag, or release was created." in normalized
    assert (
        "devtools release 1.15.53 --dry-run --skip-enterprise "
        "--skip-litellm-catalog-update" in normalized
    )
    assert "bump PR is already merged" not in normalized
    assert "devtools tag" not in normalized
    assert "gh workflow run publish.yml" not in normalized


def test_release_real_phase2_failure_keeps_resume_with_tag_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Non-dry-run Phase 2 failure keeps the existing bump-PR-merged recovery hint."""
    _stub_release_env(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "check_git_clean", lambda: None)
    monkeypatch.setattr(cli, "create_or_reset_branch", lambda _b: None)
    monkeypatch.setattr(cli, "run_command", lambda _cmd, cwd=None: "https://pr/1")
    monkeypatch.setattr(cli, "_poll_pr_until_merged", lambda *_a, **_k: None)

    def fail_notes(*_args: object, **_kwargs: object) -> tuple[str, object, bool]:
        raise RuntimeError("OpenAI error")

    monkeypatch.setattr(cli, "_generate_release_notes", fail_notes)

    result = CliRunner().invoke(
        cli.cli,
        [
            "release",
            "1.15.53",
            "--skip-enterprise",
            "--skip-litellm-catalog-update",
        ],
    )

    assert result.exit_code == 1
    assert (
        "Phase 2 failed before PyPI publish. The bump PR is already merged."
        in result.output
    )
    assert "devtools tag" in result.output


def test_release_real_success_keeps_release_complete_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Non-dry-run success preserves the existing completion message."""
    _stub_release_env(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "check_git_clean", lambda: None)
    monkeypatch.setattr(cli, "create_or_reset_branch", lambda _b: None)
    monkeypatch.setattr(cli, "run_command", lambda _cmd, cwd=None: "https://pr/1")
    monkeypatch.setattr(cli, "_poll_pr_until_merged", lambda *_a, **_k: None)
    monkeypatch.setattr(
        cli,
        "_generate_release_notes",
        lambda *args, **kwargs: ("## Notes", None, False),
    )
    monkeypatch.setattr(cli, "_create_tag_and_release", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_trigger_pypi_publish", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli, "_update_deployment_test_repos", lambda *args, **kwargs: None
    )

    result = CliRunner().invoke(
        cli.cli,
        [
            "release",
            "1.15.53",
            "--skip-enterprise",
            "--skip-litellm-catalog-update",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Release 1.15.53 complete!" in result.output
    assert "Dry run for release" not in result.output


def test_release_dry_run_phase1_failure_preserves_dry_run_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Phase 1 dry-run failure preserves --dry-run in the resume hint."""
    _stub_release_env(monkeypatch, tmp_path)

    def fail_bump(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("version file parse error")

    monkeypatch.setattr(cli, "_update_all_versions", fail_bump)

    result = CliRunner().invoke(
        cli.cli,
        [
            "release",
            "1.15.53",
            "--dry-run",
            "--skip-enterprise",
            "--skip-litellm-catalog-update",
        ],
    )

    assert result.exit_code == 1
    normalized = re.sub(r"[│\s]+", " ", result.output)
    assert "Phase 1 failed." in normalized
    assert (
        "devtools release 1.15.53 --dry-run --skip-enterprise "
        "--skip-litellm-catalog-update" in normalized
    )


def test_release_real_phase3_failure_preserves_no_edit_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Non-dry-run Phase 3 failure preserves --no-edit in the resume hint."""
    _stub_release_env(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_ENTERPRISE_REPO", "crewAIInc/enterprise")
    monkeypatch.setattr(cli, "_ENTERPRISE_VERSION_DIRS", ["."])
    monkeypatch.setattr(cli, "_ENTERPRISE_CREWAI_DEP_PATH", "pyproject.toml")
    monkeypatch.setattr(cli, "check_git_clean", lambda: None)
    monkeypatch.setattr(cli, "create_or_reset_branch", lambda _b: None)
    monkeypatch.setattr(cli, "run_command", lambda _cmd, cwd=None: "https://pr/1")
    monkeypatch.setattr(cli, "_poll_pr_until_merged", lambda *_a, **_k: None)
    monkeypatch.setattr(
        cli,
        "_generate_release_notes",
        lambda *args, **kwargs: ("## Notes", None, False),
    )
    monkeypatch.setattr(cli, "_create_tag_and_release", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_trigger_pypi_publish", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli, "_update_deployment_test_repos", lambda *args, **kwargs: None
    )

    def fail_enterprise(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("enterprise PR error")

    monkeypatch.setattr(cli, "_release_enterprise", fail_enterprise)

    result = CliRunner().invoke(
        cli.cli,
        [
            "release",
            "1.15.53",
            "--no-edit",
            "--skip-litellm-catalog-update",
        ],
    )

    assert result.exit_code == 1
    normalized = re.sub(r"[│\s]+", " ", result.output)
    assert "Phase 3 (enterprise) failed." in normalized
    assert "devtools release 1.15.53 --skip-to-enterprise --no-edit" in normalized
