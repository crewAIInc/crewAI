"""Freshness of the cached PyPI yank status."""

import json
from pathlib import Path
from urllib import request
from urllib.error import URLError

import crewai_core.version as version_module
import pytest


@pytest.fixture
def stale_yanked_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache_file = tmp_path / "version_cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "version": "1.15.46",
                "timestamp": "2000-01-01T00:00:00",
                "current_version": "0.0.1",
                "current_version_yanked": True,
                "current_version_yanked_reason": "old release",
            }
        )
    )
    monkeypatch.setattr(version_module, "_get_cache_file", lambda: cache_file)
    monkeypatch.setattr(version_module, "get_crewai_version", lambda: "1.15.47")
    return cache_file


def test_stale_cache_does_not_label_the_installed_version_yanked(
    stale_yanked_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale cache describes a previous install; without network, report unknown."""

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise URLError("offline")

    monkeypatch.setattr(request, "urlopen", _fail)

    assert version_module.is_current_version_yanked() == (False, "")
