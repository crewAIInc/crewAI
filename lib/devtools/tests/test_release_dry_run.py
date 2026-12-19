"""Tests for ``devtools release --dry-run`` recovery hints and completion output."""

from pathlib import Path
from unittest.mock import MagicMock

from click.testing import CliRunner
from crewai_devtools import cli
import pytest


def _patch_common(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    hints: list[str] = []
    monkeypatch.setattr(cli, "check_gh_installed", lambda: None)
    monkeypatch.setattr(cli, "check_git_clean", lambda: None)
    monkeypatch.setattr(cli, "get_packages", lambda _lib_dir: [])
    monkeypatch.setattr(cli, "_resume_hint", hints.append)
    monkeypatch.setattr(cli, "run_command", lambda _cmd, cwd=None: "")
    monkeypatch.chdir(tmp_path)
    return hints


def test_phase_0_dry_run_failure_preserves_dry_run_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hints = _patch_common(monkeypatch, tmp_path)

    def fail_catalog(*_args, **_kwargs):
        raise RuntimeError("catalog boom")

    monkeypatch.setattr(cli, "_update_catalog_and_create_pr", fail_catalog)

    result = CliRunner().invoke(
        cli.release,
        ["1.0.0", "--dry-run", "--no-edit", "--skip-enterprise"],
    )

    assert result.exit_code == 1
    assert hints == [
        (
            "Phase 0 failed. Fix the issue, then re-run:\n\n"
            "  devtools release 1.0.0 --dry-run --no-edit --skip-enterprise"
        )
    ]


def test_phase_1_dry_run_failure_preserves_dry_run_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hints = _patch_common(monkeypatch, tmp_path)

    def fail_versions(*_args, **_kwargs):
        raise RuntimeError("version boom")

    monkeypatch.setattr(cli, "_update_all_versions", fail_versions)

    result = CliRunner().invoke(
        cli.release,
        [
            "1.0.0",
            "--dry-run",
            "--skip-enterprise",
            "--skip-litellm-catalog-update",
        ],
    )

    assert result.exit_code == 1
    assert hints == [
        (
            "Phase 1 failed. Fix the issue, then re-run:\n\n"
            "  devtools release 1.0.0 --dry-run --skip-enterprise "
            "--skip-litellm-catalog-update"
        )
    ]


def test_phase_2_dry_run_failure_does_not_claim_merged_bump(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hints = _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_update_all_versions", lambda *_a, **_kw: None)

    def fail_notes(*_args, **_kwargs):
        raise RuntimeError("notes boom")

    monkeypatch.setattr(cli, "_generate_release_notes", fail_notes)

    result = CliRunner().invoke(
        cli.release,
        [
            "1.0.0",
            "--dry-run",
            "--skip-enterprise",
            "--skip-litellm-catalog-update",
        ],
    )

    assert result.exit_code == 1
    assert len(hints) == 1
    assert "already merged" not in hints[0]
    assert "devtools tag" not in hints[0]
    assert (
        "devtools release 1.0.0 --dry-run --skip-enterprise "
        "--skip-litellm-catalog-update" in hints[0]
    )


def test_phase_2_normal_failure_keeps_tag_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hints = _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "create_or_reset_branch", lambda _b: None)
    monkeypatch.setattr(cli, "_update_all_versions", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_poll_pr_until_merged", lambda *_a, **_kw: None)

    def fail_notes(*_args, **_kwargs):
        raise RuntimeError("notes boom")

    monkeypatch.setattr(cli, "_generate_release_notes", fail_notes)

    result = CliRunner().invoke(
        cli.release,
        ["1.0.0", "--skip-enterprise", "--skip-litellm-catalog-update"],
    )

    assert result.exit_code == 1
    assert len(hints) == 1
    assert "The bump PR is already merged." in hints[0]
    assert "devtools tag" in hints[0]


def test_dry_run_and_normal_completion_messages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "create_or_reset_branch", lambda _b: None)
    monkeypatch.setattr(cli, "_update_all_versions", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_poll_pr_until_merged", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        cli,
        "_generate_release_notes",
        lambda *_a, **_kw: ("notes", MagicMock(), False),
    )
    monkeypatch.setattr(cli, "_update_docs_and_create_pr", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_create_tag_and_release", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_trigger_pypi_publish", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli, "_update_deployment_test_repos", lambda *_a, **_kw: None)

    dry_result = CliRunner().invoke(
        cli.release,
        [
            "1.0.0",
            "--dry-run",
            "--skip-enterprise",
            "--skip-litellm-catalog-update",
        ],
    )
    assert dry_result.exit_code == 0
    assert "Dry run for release 1.0.0 completed successfully." in dry_result.output
    assert "Release 1.0.0 complete!" not in dry_result.output

    real_result = CliRunner().invoke(
        cli.release,
        ["1.0.0", "--skip-enterprise", "--skip-litellm-catalog-update"],
    )
    assert real_result.exit_code == 0
    assert "Release 1.0.0 complete!" in real_result.output
