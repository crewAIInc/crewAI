"""Version checks must tolerate cache locations that cannot be written."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from crewai_core import version
import pytest


@pytest.fixture
def cache_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    path = tmp_path / "cache"
    monkeypatch.setattr(
        "crewai_core.version.appdirs.user_cache_dir", lambda _: str(path)
    )
    version._get_cache_file.cache_clear()
    yield path
    version._get_cache_file.cache_clear()


def test_version_check_survives_unusable_cache_dir(cache_path: Path) -> None:
    cache_path.write_text("occupied", encoding="utf-8")
    with patch("crewai_core.version.request.urlopen") as fetch:
        fetch.return_value.__enter__.return_value.read.return_value = (
            b'{"releases": {"1.0.0": [{"yanked": false}]}}'
        )
        assert version.get_latest_version_from_pypi() == "1.0.0"
    assert cache_path.read_text(encoding="utf-8") == "occupied"


def test_cache_write_error_does_not_hide_fetched_version(cache_path: Path) -> None:
    cache_path.mkdir()
    with (
        patch.object(Path, "write_text", side_effect=PermissionError),
        patch("crewai_core.version.request.urlopen") as fetch,
    ):
        fetch.return_value.__enter__.return_value.read.return_value = (
            b'{"releases": {"1.0.0": [{"yanked": false}]}}'
        )
        assert version.get_latest_version_from_pypi() == "1.0.0"


def test_yank_check_survives_unusable_cache_dir_offline(cache_path: Path) -> None:
    cache_path.write_text("occupied", encoding="utf-8")
    with patch("crewai_core.version.request.urlopen", side_effect=URLError("offline")):
        assert version.is_current_version_yanked() == (False, "")


def test_missing_cache_dir_is_created_on_successful_refresh(cache_path: Path) -> None:
    with patch("crewai_core.version.request.urlopen") as fetch:
        fetch.return_value.__enter__.return_value.read.return_value = (
            b'{"releases": {"1.0.0": [{"yanked": false}]}}'
        )
        assert version.get_latest_version_from_pypi() == "1.0.0"
        assert version.get_latest_version_from_pypi() == "1.0.0"
    fetch.assert_called_once()
    assert (cache_path / "version_cache.json").is_file()
