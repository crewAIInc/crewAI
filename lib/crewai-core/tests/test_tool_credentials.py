"""Environment construction for private tool-repository indexes."""

from __future__ import annotations

from typing import Any

from crewai_core.tool_credentials import build_env_with_all_tool_credentials
import pytest


def _patch_settings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    username: str | None = "saved-user",
    password: str | None = "saved-password",  # noqa: S107
) -> None:
    """Replace Settings with one that has the given saved credentials."""

    class _Settings:
        tool_repository_username = username
        tool_repository_password = password

    monkeypatch.setattr("crewai_core.tool_credentials.Settings", _Settings)


def _patch_pyproject(
    monkeypatch: pytest.MonkeyPatch, pyproject: dict[str, Any]
) -> None:
    """Make read_toml return ``pyproject`` instead of reading the disk."""
    monkeypatch.setattr(
        "crewai_core.tool_credentials.read_toml", lambda *a, **k: pyproject
    )


def test_a_malformed_index_does_not_skip_later_private_indexes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-string ``index`` must not drop credentials for indexes after it."""
    _patch_settings(monkeypatch)
    _patch_pyproject(
        monkeypatch,
        {
            "tool": {
                "uv": {
                    "sources": {
                        "first": {"index": "private-a"},
                        "broken": {"index": 42},
                        "last": {"index": "private-b"},
                    }
                }
            }
        },
    )

    env = build_env_with_all_tool_credentials()

    assert env["UV_INDEX_PRIVATE_A_USERNAME"] == "saved-user"
    assert env["UV_INDEX_PRIVATE_B_USERNAME"] == "saved-user"
    assert env["UV_INDEX_PRIVATE_B_PASSWORD"] == "saved-password"
